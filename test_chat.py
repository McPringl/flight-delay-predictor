"""Tests for the chatbot and the predictor. No internet needed.

Run from the project folder:   python -m unittest
"""

import unittest
from datetime import date, time
from unittest.mock import patch

import predictor
from chatbot import CITY_TO_AIRPORT, FlightChat, assign_airports, find_date, find_hour_shift, find_time

FRIDAY = date(2026, 12, 25)
_, ARTIFACTS, _ = predictor.load_model()
AIRPORTS = set(ARTIFACTS["categories"]["origin"])


def fake_predict(slots: dict) -> dict:
    return {"probability": 0.2, "label": "Moderate risk", "route_known": True, "carrier_rate": 0.2,
            "route_rate": 0.2, "origin_hour_rate": 0.2, "weather_source": "test", "weather_text": "test"}


def real_predict(slots: dict) -> dict:
    return predictor.predict_flight(slots["carrier"], slots["origin"], slots["dest"],
                                    slots["flight_num"], slots["date"], slots["time"])


def chat(*messages: str, predict=fake_predict) -> tuple[FlightChat, str]:
    """Send the messages to a new chat; return the chat and its last reply."""
    bot = FlightChat(ARTIFACTS["categories"]["carrier"], sorted(AIRPORTS), predict,
                     predictor.AIRLINE_NAMES, today_fn=lambda: FRIDAY)
    reply = ""
    for message in messages:
        reply = bot.reply(message)
    return bot, reply


class UnderstandingTests(unittest.TestCase):
    def test_every_city_is_understood_as_origin_and_destination(self):
        for city, code in CITY_TO_AIRPORT.items():
            for name in (city, city.title(), city.upper()):
                with self.subTest(city=name):
                    self.assertEqual(assign_airports(f"from {name} to ADK", AIRPORTS), {"origin": code, "dest": "ADK"})
                    self.assertEqual(assign_airports(f"from ADK to {name}", AIRPORTS), {"origin": "ADK", "dest": code})

    def test_city_with_its_other_airport(self):
        for name, code in {"Chicago Midway": "MDW", "chicago midway": "MDW", "Chicago, Midway": "MDW",
                           "Midway, Chicago": "MDW", "Chicago (MDW)": "MDW", "Washington Dulles": "IAD",
                           "New York LaGuardia": "LGA", "New York La Guardia": "LGA", "New York LGA": "LGA",
                           "New York Newark": "EWR", "Houston Hobby": "HOU", "Dallas Love Field": "DAL",
                           "New York JFK": "JFK", "Chicago": "ORD"}.items():
            with self.subTest(name=name):
                self.assertEqual(assign_airports(f"from {name} to ATL", AIRPORTS), {"origin": code, "dest": "ATL"})
                self.assertEqual(assign_airports(f"from ATL to {name}", AIRPORTS), {"origin": "ATL", "dest": code})
                self.assertEqual(assign_airports(f"to {name} from ATL", AIRPORTS), {"origin": "ATL", "dest": code})
                self.assertEqual(assign_airports(name, AIRPORTS, "dest"), {"dest": code})
        self.assertEqual(assign_airports("Chicago Miami", AIRPORTS), {"origin": "ORD", "dest": "MIA"})

    def test_unknown_san_city_is_not_san_diego(self):
        self.assertEqual(assign_airports("from ATL to San Angelo", AIRPORTS), {"origin": "ATL"})
        self.assertEqual(assign_airports("from ATL to SAN", AIRPORTS), {"origin": "ATL", "dest": "SAN"})

    def test_times(self):
        for text, expected in {"9:30 am": time(9, 30), "9.30 am": time(9, 30), "6 pm": time(18, 0),
                               "at 6 p.m.": time(18, 0), "12 am": time(0, 0), "14:35": time(14, 35),
                               "noon": time(12, 0), "9.5 am": None, "25:00": None}.items():
            with self.subTest(text=text):
                self.assertEqual(find_time(text), expected)

    def test_shifts(self):
        for text, expected in {"2 hours later": 120, "2.5 hours later": 150, "90 minutes earlier": -90,
                               "120 minutes later": 120, "an hour later": 60,
                               "1 hour 30 minutes later": 90, "1 hour and 30 mins earlier": -90,
                               "half an hour later": 30, "a half hour earlier": -30,
                               "an hour and a half later": 90, "2 and a half hours later": 150,
                               "tomorrow": None}.items():
            with self.subTest(text=text):
                self.assertEqual(find_hour_shift(text), expected)

    def test_weekdays(self):
        self.assertEqual(find_date("friday", FRIDAY), FRIDAY)
        self.assertEqual(find_date("next friday", FRIDAY), date(2027, 1, 1))
        self.assertEqual(find_date("next monday", FRIDAY), date(2026, 12, 28))
        for text, day in {"mon": 28, "tues": 29, "Wed": 30, "thurs": 31, "fri": 25, "sat": 26, "SUN": 27}.items():
            with self.subTest(text=text):
                self.assertEqual(find_date(f"ATL to LAX {text} 9am", FRIDAY), date(2026, 12, day))
        self.assertIsNone(find_date("from ATL to SAT at 9am", FRIDAY))

    def test_airport_order_and_lowercase(self):
        for text, origin, dest in [
            ("to Boston from Denver", "DEN", "BOS"), ("fly to Boston from Denver", "DEN", "BOS"),
            ("I need to be in Miami from Boston", "BOS", "MIA"), ("I want to fly from Denver to Seattle", "DEN", "SEA"),
            ("I want to fly ATL to LAX", "ATL", "LAX"), ("Delta 9am atl to lax tomorrow", "ATL", "LAX"),
            ("delta atl lax tomorrow", "ATL", "LAX"), ("atl-lax", "ATL", "LAX"), ("atlanta to lax", "ATL", "LAX"),
            ("atl to lax sat", "ATL", "LAX"), ("ATL to LAX SAT", "ATL", "LAX"), ("SAT to LAX", "SAT", "LAX"),
            ("from ATL to SAT", "ATL", "SAT"), ("what if from Boston instead of Denver", "BOS", None),
            ("from Boston to the west coast, LAX", "BOS", "LAX"),
            ("to Boston instead of Seattle", None, "BOS"), ("change it to sat", None, None),
            ("how far is it to boston", None, "BOS"), ("what day to fly", None, None),
        ]:
            with self.subTest(text=text):
                result = assign_airports(text, AIRPORTS)
                self.assertEqual((result.get("origin"), result.get("dest")), (origin, dest))


class ConversationTests(unittest.TestCase):
    def test_answering_one_question_at_a_time(self):
        for origin, dest in [("Atlanta", "LAX"), ("atl", "lax"), ("from Atlanta", "to Los Angeles")]:
            with self.subTest(origin=origin, dest=dest):
                bot, reply = chat("Delta", origin, dest, "tomorrow", "9:30 am")
                self.assertEqual((bot.slots["origin"], bot.slots["dest"]), ("ATL", "LAX"))
                self.assertIn("20% chance", reply)

    def test_weekday_reply_does_not_change_the_airport(self):
        for day in ("sat", "Sat", "sun"):
            with self.subTest(day=day):
                bot, _ = chat("Delta from ATL to LAX at 9am", day)
                self.assertEqual((bot.slots["origin"], bot.slots["dest"]), ("ATL", "LAX"))

    def test_sat_answers_an_airport_question(self):
        bot, _ = chat("Delta from ATL", "sat")
        self.assertEqual((bot.slots["dest"], bot.slots["date"]), ("SAT", None))

    def test_unknown_place_is_explained(self):
        for messages in (["Delta from Atlanta to London tomorrow 9am"], ["delta from atlanta to london tomorrow 9am"],
                         ["Delta from Atlanta tomorrow 9am", "London"], ["Delta from Atlanta tomorrow 9am", "to LHR"]):
            with self.subTest(messages=messages):
                bot, reply = chat(*messages)
                self.assertIn("don't know a US airport for", reply)
                self.assertIn("Where are you flying **to**?", reply)
                self.assertIn("ATL → LAX", bot.reply("LAX"))

    def test_unknown_place_keeps_a_complete_flight(self):
        bot, reply = chat("Delta from ATL to LAX tomorrow 9am", "what if it goes to London?")
        self.assertIn("I still have ATL → LAX", reply)
        self.assertNotIn("% chance", reply)

    def test_ordinary_words_are_not_unknown_places(self):
        flight = "Delta from ATL to LAX tomorrow 9am"
        for message in ("change it to Friday", "change to United", "change it to 5 pm", "I want to leave at noon",
                        "Can I change to Sat", "move it from Fri to Mon", "switch to an hour later",
                        "I would like to pay less, try friday"):
            with self.subTest(message=message):
                self.assertIn("% chance", chat(flight, message)[1])

    def test_bad_date_keeps_the_time(self):
        bot, reply = chat("Delta from ATL to LAX on 2019-05-05 at 9am")
        self.assertIn("between 2023 and 2030", reply)
        self.assertEqual(bot.slots["time"], time(9, 0))
        self.assertIn("% chance", bot.reply("tomorrow"))
        bot.reply("2030-12-31 at 11 pm")
        self.assertIn("between 2023 and 2030", bot.reply("2 hours later"))
        self.assertEqual((bot.slots["date"], bot.slots["time"]), (date(2030, 12, 31), time(23, 0)))

    def test_same_airport_twice_is_rejected_then_recovers(self):
        bot, reply = chat("Delta from Atlanta tomorrow 9am", "Atlanta")
        self.assertIn("can't be the same", reply)
        self.assertIn("ATL → LAX", bot.reply("LAX"))

    def test_shift_across_midnight_changes_the_date(self):
        bot, _ = chat("Delta from ATL to LAX tomorrow at 11 pm", "what if it leaves 2 hours later?")
        self.assertEqual((bot.slots["date"], bot.slots["time"]), (date(2026, 12, 27), time(1, 0)))
        bot.reply("2 hours earlier")
        self.assertEqual((bot.slots["date"], bot.slots["time"]), (date(2026, 12, 26), time(23, 0)))

    def test_flight_number_is_dropped_only_when_the_airline_changes(self):
        flight = "UA 100 from Denver to Seattle tomorrow 6 pm"
        self.assertIsNone(chat(flight, "what about Delta?")[0].slots["flight_num"])
        self.assertEqual(chat(flight, "what about DL 200?")[0].slots["flight_num"], 200)
        self.assertEqual(chat(flight, "United at 7 pm")[0].slots["flight_num"], 100)
        self.assertEqual(chat("flight 100", "Delta")[0].slots["flight_num"], 100)


class PredictorTests(unittest.TestCase):
    """The real model, with the live forecast switched off."""

    def setUp(self):
        patcher = patch.object(predictor, "fetch_forecast", return_value=None)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_known_route(self):
        bot, reply = chat("Delta from ATL to LAX June 15 at 9:30 am", predict=real_predict)
        self.assertRegex(reply, r"\d+% chance")
        self.assertNotIn("no ATL → LAX flights", reply)
        self.assertIn("typical weather (history)", bot.reply("why?"))

    def test_unknown_route_warns(self):
        bot, reply = chat("Delta from ADK to HNL June 15 at 9 am", predict=real_predict)
        self.assertIn("no ADK → HNL flights", reply)
        self.assertIn("no history for this route", bot.reply("why?"))

    def test_missing_weather_message(self):
        def source(origin):
            return predictor.weather_for(origin, date(2027, 6, 15), 0, ARTIFACTS)[1]
        self.assertEqual(source("ATL"), "no history for this airport in that month and hour")
        self.assertEqual(source("ADK"), "no weather data for this airport")

    def test_app_does_not_need_the_data_folder(self):
        self.assertIn("ATL", predictor.load_airport_coordinates())
        self.assertFalse(hasattr(predictor, "DATA_DIR"))


if __name__ == "__main__":
    unittest.main()
