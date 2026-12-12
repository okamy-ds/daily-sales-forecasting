from pathlib import Path
import yaml

from src.generator import run_generator
from src.etl_eda import run_etl_eda
from src.features_baselines import run_features_baselines
from src.models import run_models
from src.evaluation import run_evaluation
from src.bonus_closures import run_bonus_closures

ROOT_DIR = Path(__file__).resolve().parent


def load_config(path: Path = ROOT_DIR / "config.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> None:
    config = load_config()
    print(f"[1/5] Запуск генератора данных (mode={config['mode']})...")
    run_generator(config)

    print("[2/5] Сборка дневной витрины и EDA...")
    run_etl_eda(config)

    print("[3/5] Генерация признаков и базовых прогнозов...")
    run_features_baselines(config)

    print("[4/5] Обучение моделей и валидация расширяющимся окном...")
    run_models(config)

    print("[5/5] Итоговая оценка метрик и анализ ошибок...")
    run_evaluation(config)

    print("[Доп.] Эксперимент с заранее известными плановыми закрытиями...")
    run_bonus_closures(config)


if __name__ == "__main__":
    main()
