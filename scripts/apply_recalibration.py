"""Recalibrate the synthetic world used to train the weekly malaria model (idempotent).

Four corrections, each documented in the README:
  1. Seasonality: the formula  1 - 0.65 cos(...)  put the MINIMUM in mid-February, although the comment says
     "peak in mid-February". It becomes  1 + 0.65 cos(...)  (peak week 8, trough week 34).
  2. Annual incidence multiplied by 0.4 (the 120-500 per 1000 per year used so far left almost no region in the low class).
  3. Test positivity = weekly incidence / 10 (it was / 400, i.e. never above 4 percent, whereas real positivity is 5 to 60 percent).
  4. Weekly cases = incidence x population / 1000 (they were also divided by 52 a second time).
The artefact is tagged calibration = "v6" so that the application only feeds weekly history to a model trained this way.

Usage (backend project root), then retrain:
    python scripts/apply_recalibration.py
    python -m ml.training_scripts.train_malaria_weekly
The accuracy and AUC-ROC change: measure them again before quoting them.
"""
from __future__ import annotations

import re
import shutil
import sys
from pathlib import Path

TRAIN = Path("ml/training_scripts/train_malaria_weekly.py")
PREDICTOR = Path("src/models/malaria_weekly_predictor.py")
SIGN_OLD, SIGN_NEW = "1.0 - 0.65 * math.cos(angle)", "1.0 + 0.65 * math.cos(angle)"


def patch_train(source: str) -> tuple[str, list[str]]:
    done: list[str] = []
    if SIGN_OLD in source:
        source = source.replace(SIGN_OLD, SIGN_NEW); done.append("seasonality sign")
    if "INCIDENCE_SCALE" not in source:
        a = 'incidence_base = rdata["incidence_moy"]   # pour 1 000 hab / an'
        if a not in source:
            raise SystemExit("Unexpected training script: incidence line not found. Nothing was changed.")
        source = source.replace(a, 'incidence_base = rdata["incidence_moy"] * INCIDENCE_SCALE   # pour 1 000 hab / an')
        source = source.replace(
            "def generer_donnees_hebdomadaires() -> pd.DataFrame:",
            "# Recalibration v6: incidence closer to WHO orders of magnitude, realistic test positivity.\n"
            "INCIDENCE_SCALE = 0.4   # annual incidences above are multiplied by this factor\n"
            "TDR_DIVISOR     = 10.0  # positivity = weekly incidence (per 1000) / 10, capped at 0.85\n\n\n"
            "def generer_donnees_hebdomadaires() -> pd.DataFrame:", 1)
        done.append("incidence scale")
    for old, new, label in (
        ("tdr_base = min(0.85, incidence_hebdo / 400)", "tdr_base = min(0.85, incidence_hebdo / TDR_DIVISOR)", "positivity scale"),
        ('cas = int(incidence_hebdo * rdata["pop"] / 1000 / 52)', 'cas = int(incidence_hebdo * rdata["pop"] / 1000)', "weekly cases"),
    ):
        if old in source:
            source = source.replace(old, new); done.append(label)
    if '"calibration"' not in source:
        patched, n = re.subn(r'(\n([ \t]*)"niveau_labels"[ \t]*:[ \t]*\{0: "VERT"[^\n]*\n)', lambda m: m.group(1) + f'{m.group(2)}"calibration"      : "v6",\n', source, count=1)
        if n == 0:
            raise SystemExit("Unexpected training script: artefact dictionary not found. Nothing was changed.")
        source = patched; done.append("calibration tag")
    return source, done


def main() -> int:
    for path in (TRAIN, PREDICTOR):
        if not path.exists():
            print(f"{path} not found. Run this script from the backend project root.")
            return 1
    changed = False
    text = TRAIN.read_text(encoding="utf-8")
    new_text, done = patch_train(text)
    if new_text != text:
        shutil.copy2(TRAIN, TRAIN.with_suffix(".py.bak-v5")); TRAIN.write_text(new_text, encoding="utf-8"); changed = True
        print(f"{TRAIN}: " + ", ".join(done))
    text = PREDICTOR.read_text(encoding="utf-8")
    if SIGN_OLD in text:
        shutil.copy2(PREDICTOR, PREDICTOR.with_suffix(".py.bak-v5")); PREDICTOR.write_text(text.replace(SIGN_OLD, SIGN_NEW), encoding="utf-8")
        print(f"{PREDICTOR}: seasonality sign"); changed = True
    if not changed:
        print("Already recalibrated. Nothing to do.")
        return 0
    print("\nNext: python -m ml.training_scripts.train_malaria_weekly   (then restart the API and run the predictions)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
