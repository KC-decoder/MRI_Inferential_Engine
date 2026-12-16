import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from brats2023_common import FILE_RE, MODALITIES, ROOT as ARCHIVE_ROOT


class BraTS2023GovernanceTests(unittest.TestCase):
    def test_expected_modalities_are_complete(self):
        self.assertEqual(
            set(MODALITIES),
            {"t1n", "t1c", "t2w", "t2f", "seg"},
        )

    def test_member_contract_accepts_only_governed_names(self):
        subject = "BraTS-GLI-00324-000"
        good = f"{ARCHIVE_ROOT}/{subject}/{subject}-t1c.nii.gz"

        self.assertIsNotNone(FILE_RE.fullmatch(good))
        self.assertIsNone(FILE_RE.fullmatch(f"../{good}"))
        self.assertIsNone(
            FILE_RE.fullmatch(
                f"{ARCHIVE_ROOT}/{subject}/{subject}-mask.nii.gz"
            )
        )


if __name__ == "__main__":
    unittest.main()
