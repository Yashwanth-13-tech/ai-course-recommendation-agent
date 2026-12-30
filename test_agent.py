import io
import json
import os
import unittest
from unittest import mock
import agent


class AgentTests(unittest.TestCase):
    def setUp(self):
        self.courses, self.providers = agent.load_catalog()
        self.profile = {"background": "Graduate", "goals": "machine learning", "known_skills": ["Python", "statistics"]}

    def test_order_and_deduplication(self):
        path = agent.plan(["visualization", "machine_learning"], set(), self.providers)
        learned = set()
        for course in path:
            self.assertTrue(set(course["requires"]) <= learned)
            self.assertNotIn(course["provides"], learned)
            learned.add(course["provides"])
        self.assertTrue({"visualization", "machine_learning"} <= learned)

    def test_known_and_unknown_skills(self):
        known, unknown = agent.known_skill_ids(["Python", "statistics", "Excel"], self.providers)
        self.assertEqual(unknown, ["Excel"])
        path = agent.plan(["machine_learning"], known, self.providers)
        self.assertEqual([c["provides"] for c in path], ["pandas", "machine_learning"])

    def test_invalid_inputs_and_cycle(self):
        with self.assertRaises(ValueError):
            agent.validate_profile({"background": "", "goals": "x", "known_skills": []})
        with self.assertRaises(ValueError):
            agent.offline_targets({"goals": "learn music"})
        cyclic = {"a": {"requires": ["b"]}, "b": {"requires": ["a"]}}
        with self.assertRaises(ValueError):
            agent.plan(["a"], set(), cyclic)

    def test_model_response_is_validated(self):
        def response(target):
            body = {"choices": [{"message": {"content": json.dumps({"targets": [target], "reason": "Relevant to the goal"})}}]}
            return io.BytesIO(json.dumps(body).encode())
        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "test"}):
            with mock.patch("agent.urllib.request.urlopen", return_value=response("machine_learning")):
                targets, reason = agent.llm_targets(self.profile, self.providers, "test-model")
                self.assertEqual(targets, ["machine_learning"])
                self.assertTrue(reason)
            with mock.patch("agent.urllib.request.urlopen", return_value=response("invented")):
                with self.assertRaises(ValueError):
                    agent.llm_targets(self.profile, self.providers, "test-model")


if __name__ == "__main__":
    unittest.main()
