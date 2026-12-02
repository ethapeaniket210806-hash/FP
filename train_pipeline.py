import time
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("PipelineRunner")

from src.data_preprocessing import prepare_train_test_data
from src.train_models import train_and_save_all_models
from src.evaluate_models import evaluate_all_models

if __name__ == "__main__":
    t0 = time.time()
    logger.info("=== STEP 1: PREPARING TRAIN / TEST DATA ===")
    X_train, X_test, y_train, y_test, preprocessor, feature_names = prepare_train_test_data()

    logger.info("=== STEP 2: TRAINING ALL 4 CLASSIFIERS ===")
    train_res = train_and_save_all_models(X_train, y_train)

    logger.info("=== STEP 3: EVALUATING ALL 4 MODELS ===")
    eval_res = evaluate_all_models(
        models=train_res["models"],
        X_test=X_test,
        y_test=y_test,
        training_times=train_res["training_times"],
        feature_names=feature_names,
    )

    logger.info("=== EVALUATION RESULTS SUMMARY ===")
    for m_name, m_metrics in eval_res["metrics_summary"].items():
        logger.info(
            f"{m_name:22s} | Acc: {m_metrics['accuracy']:.4f} | Prec: {m_metrics['precision']:.4f} | "
            f"Rec: {m_metrics['recall']:.4f} | F1: {m_metrics['f1_score']:.4f} | "
            f"AUC: {m_metrics['roc_auc']:.4f} | Time: {m_metrics['training_time_seconds']}s"
        )

    logger.info("=== BEST MODEL SELECTION ===")
    logger.info(eval_res["best_model_selection"]["justification"])
    logger.info(f"Total pipeline execution time: {time.time()-t0:.2f}s")
