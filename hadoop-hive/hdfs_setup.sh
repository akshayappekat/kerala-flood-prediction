#!/usr/bin/env bash
# ==============================================================================
# HDFS Setup & Dataset Ingestion Script for Kerala Flood Prediction
# ==============================================================================

set -e

echo "=== [1/4] Checking Hadoop and HDFS Availability ==="
if ! command -v hdfs &> /dev/null; then
    echo "[ERROR] 'hdfs' command not found in PATH."
    echo "Ensure Hadoop is installed and HADOOP_HOME/bin is in PATH."
    echo "For local environments without Hadoop, execute 'python hadoop-hive/local_hive_runner.py'."
    exit 1
fi

echo "Verifying HDFS NameNode status..."
hdfs dfsadmin -report > /dev/null 2>&1 || {
    echo "[ERROR] HDFS NameNode is unreachable. Start Hadoop services using: start-dfs.sh"
    exit 1
}

echo "=== [2/4] Creating HDFS Logical Storage Directories ==="
hdfs dfs -mkdir -p /flood_prediction/raw
hdfs dfs -mkdir -p /flood_prediction/processed
hdfs dfs -mkdir -p /flood_prediction/analytics

echo "=== [3/4] Ingesting kerala.csv into HDFS Raw Storage ==="
DATA_PATH="data/raw/kerala.csv"
if [ ! -f "$DATA_PATH" ]; then
    DATA_PATH="kerala.csv"
fi

if [ ! -f "$DATA_PATH" ]; then
    echo "[ERROR] kerala.csv not found at data/raw/kerala.csv or project root."
    exit 1
fi

echo "Uploading $DATA_PATH to HDFS /flood_prediction/raw/ ..."
hdfs dfs -put -f "$DATA_PATH" /flood_prediction/raw/kerala.csv

echo "=== [4/4] Verifying Ingested Dataset in HDFS ==="
hdfs dfs -ls -h /flood_prediction/raw/
echo "Verification complete. Dataset is ready for Apache Hive external table mapping."
