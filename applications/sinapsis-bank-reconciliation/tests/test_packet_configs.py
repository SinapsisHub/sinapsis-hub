"""Validate the packet-based examples without importing LLM or matcher backends."""

import unittest
from pathlib import Path

import yaml


class PacketConfigs(unittest.TestCase):
    def test_packet_selection(self) -> None:
        """Keep the original input packets in order and select intermediates by source."""
        directory = Path(__file__).resolve().parents[1] / "examples" / "inference"
        for variant in ("local", "light", "openai"):
            with self.subTest(variant=variant):
                graph = yaml.safe_load((directory / f"packets_{variant}.yaml").read_text(encoding="utf-8"))
                nodes = {node["template_name"]: node for node in graph["templates"]}
                self.assertNotIn("Tables", nodes)
                exact = nodes["ExactMatcher"]
                self.assertEqual(exact["template_input"], "InputTemplate")
                self.assertEqual(exact["attributes"]["from_packet_index"], 0)
                self.assertEqual(exact["attributes"]["to_packet_index"], 1)
                fuzzy = nodes["FuzzyMatcher"]["attributes"]
                self.assertEqual(fuzzy["from_source"], exact["attributes"]["no_exact_matches_source"])
                self.assertEqual(fuzzy["to_packet_index"], 1)
                for name in ("Reconcile", "CaseBuilder", "Resolver", "SummaryTable"):
                    attributes = nodes[name]["attributes"]
                    self.assertEqual(attributes["bank_packet_index"], 0)
                    self.assertNotIn("bank_source", attributes)
                    if name != "CaseBuilder":
                        self.assertEqual(attributes["erp_packet_index"], 1)
                        self.assertNotIn("erp_source", attributes)
                self.assertTrue(nodes["Reconcile"]["attributes"]["overwrite"])
