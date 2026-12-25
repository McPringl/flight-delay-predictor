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
                    self.assertEqual(assign_airports(f"from {name} to ANC", AIRPORTS), {"origin": code, "dest": "ANC"})
                    self.assertEqual(assign_airports(f"from ANC to {name}", AIRPORTS), {"origin": "ANC", "dest": code})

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
