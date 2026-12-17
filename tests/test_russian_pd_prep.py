import unittest

from scripts.prepare_russian_pd import make_uray_tokenizer
from modules import ModuleRegistry
from values import DictValue


class RussianPDBPEConversionTests(unittest.TestCase):
    def test_byte_level_merges_convert_to_uray_ids_in_rank_order(self):
        tokenizer = make_uray_tokenizer(
            [
                ["h", "i"],
                ["hi", "!"],
                ["Ġ", "hi!"],
            ],
            ["<bos>", "<eos>"],
            min_frequency=2,
        )

        self.assertEqual(tokenizer["vocab_size"], 261)
        self.assertEqual(
            tokenizer["merges"],
            [[ord("h"), ord("i")], [256, ord("!")], [32, 257]],
        )
        self.assertEqual(tokenizer["special_tokens"], ["<bos>", "<eos>"])

    def test_invalid_merge_order_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "constituent token"):
            make_uray_tokenizer([["not-trained", "yet"]])

    def test_converted_tokenizer_round_trips_through_uray_bpe(self):
        plain = make_uray_tokenizer(
            [["h", "i"], ["hi", "!"], ["Ġ", "hi!"]],
            ["<bos>", "<eos>"],
        )
        tokenizer = DictValue()
        for key, value in plain.items():
            tokenizer[key] = value
        nn = ModuleRegistry().get("nn")

        token_ids = nn.members["bpe_encode"].fn([tokenizer, " hi!"])

        self.assertEqual(token_ids, [258])
        self.assertEqual(nn.members["bpe_decode"].fn([tokenizer, token_ids]), " hi!")


if __name__ == "__main__":
    unittest.main()
