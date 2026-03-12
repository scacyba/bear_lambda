import json
import logging
import os
import tempfile
from typing import Any, Dict, List
from urllib.parse import unquote_plus

import boto3
import cv2
from ultralytics import YOLO

logger = logging.getLogger()
logger.setLevel(logging.INFO)

s3_client = boto3.client("s3")
MODEL_PATH = os.getenv("MODEL_PATH", "/var/task/model/best.pt")

# Load once during cold start
logger.info("Loading YOLO model from %s", MODEL_PATH)
model = YOLO(MODEL_PATH)
logger.info("YOLO model loaded")


def _extract_s3_info_from_record(record: Dict[str, Any]) -> Dict[str, str]:
    """Extract bucket/key from one SQS record body that wraps an S3 event."""
    body = record.get("body", "{}")
    body_payload = json.loads(body)

    # S3 notifications usually arrive as {'Records': [{'s3': {...}}]}
    s3_records: List[Dict[str, Any]] = body_payload.get("Records", [])
    if not s3_records:
        raise ValueError("SQS body does not contain S3 event records")

    s3_obj = s3_records[0].get("s3", {})
    bucket = s3_obj.get("bucket", {}).get("name")
    key = s3_obj.get("object", {}).get("key")

    if not bucket or not key:
        raise ValueError("Missing s3 bucket or key in event record")

    return {"bucket": bucket, "key": unquote_plus(key)}


def _run_bear_detection(local_image_path: str) -> Dict[str, Any]:
    """Run YOLO inference and return bear detection result."""
    image = cv2.imread(local_image_path)
    if image is None:
        raise ValueError(f"Unable to read image at {local_image_path}")

    results = model(image)

    best_confidence = 0.0
    bear_detected = False

    for result in results:
        boxes = result.boxes
        if boxes is None or boxes.cls is None or boxes.conf is None:
            continue

        classes = boxes.cls.tolist()
        confidences = boxes.conf.tolist()

        for class_id, confidence in zip(classes, confidences):
            class_name = model.names.get(int(class_id), "")
            if str(class_name).lower() == "bear":
                bear_detected = True
                best_confidence = max(best_confidence, float(confidence))

    return {
        "bear_detected": bear_detected,
        "confidence": float(best_confidence),
    }


def _process_record(record: Dict[str, Any]) -> Dict[str, Any]:
    s3_info = _extract_s3_info_from_record(record)
    bucket = s3_info["bucket"]
    key = s3_info["key"]

    file_suffix = os.path.splitext(key)[1] or ".jpg"
    with tempfile.NamedTemporaryFile(dir="/tmp", suffix=file_suffix, delete=False) as tmp_file:
        local_path = tmp_file.name

    try:
        logger.info("Downloading s3://%s/%s to %s", bucket, key, local_path)
        s3_client.download_file(bucket, key, local_path)

        detection_result = _run_bear_detection(local_path)

        logger.info(
            "Detection result for s3://%s/%s -> %s",
            bucket,
            key,
            json.dumps(detection_result),
        )

        return {
            "bucket": bucket,
            "key": key,
            "result": detection_result,
            "status": "ok",
        }
    finally:
        if os.path.exists(local_path):
            os.remove(local_path)


def lambda_handler(event: Dict[str, Any], context: Any) -> Dict[str, Any]:
    """AWS Lambda handler for batched SQS events."""
    records = event.get("Records", [])
    logger.info("Received %d SQS record(s)", len(records))

    batch_results: List[Dict[str, Any]] = []
    failures: List[Dict[str, str]] = []

    for record in records:
        message_id = record.get("messageId", "unknown")
        try:
            processed = _process_record(record)
            batch_results.append({
                "messageId": message_id,
                **processed,
            })
        except Exception as exc:  # noqa: BLE001
            logger.exception("Failed processing SQS message %s", message_id)
            failures.append({"itemIdentifier": message_id})
            batch_results.append({
                "messageId": message_id,
                "status": "error",
                "error": str(exc),
            })

    # Batch response shape for SQS partial batch failure support.
    return {
        "statusCode": 200,
        "results": batch_results,
        "batchItemFailures": failures,
    }
