from __future__ import annotations

import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import app


class HealthReadinessTests(unittest.TestCase):
    def health_response(self, predictor, service_token):
        request = SimpleNamespace(
            app=SimpleNamespace(
                state=SimpleNamespace(predictor=predictor),
            ),
        )
        with patch.object(app, "EXPECTED_SERVICE_TOKEN", service_token):
            return app.health(request)

    def test_health_is_ready_when_model_and_token_are_configured(self):
        response = self.health_response(object(), "configured-token")

        self.assertEqual(response.status_code, 200)
        body = json.loads(response.body)
        self.assertEqual(body["status"], "ok")
        self.assertTrue(body["stage1_loaded"])
        self.assertTrue(body["stage2_loaded"])

    def test_health_is_unavailable_when_service_token_is_missing(self):
        response = self.health_response(object(), "")

        self.assertEqual(response.status_code, 503)
        body = json.loads(response.body)
        self.assertEqual(body["status"], "unavailable")
        self.assertTrue(body["stage1_loaded"])
        self.assertTrue(body["stage2_loaded"])

    def test_health_is_unavailable_when_model_is_missing(self):
        response = self.health_response(None, "configured-token")

        self.assertEqual(response.status_code, 503)
        body = json.loads(response.body)
        self.assertEqual(body["status"], "unavailable")
        self.assertFalse(body["stage1_loaded"])
        self.assertFalse(body["stage2_loaded"])


if __name__ == "__main__":
    unittest.main()
