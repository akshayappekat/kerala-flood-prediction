@echo off
REM ==============================================================================
REM HDFS Setup and Ingestion Batch Script for Windows / Single-Node Hadoop
REM ==============================================================================

echo === [1/4] Checking Hadoop and HDFS Availability on Windows ===
where hdfs >nul 2>nul
if %ERRORLEVEL% neq 0 (
    echo [ERROR] 'hdfs' command not found in Windows PATH.
    echo Ensure HADOOP_HOME is defined and %%HADOOP_HOME%%\bin is in your PATH.
    echo For local development without Hadoop, run: python hadoop-hive/local_hive_runner.py
    exit /b 1
)

echo === [2/4] Creating HDFS Logical Storage Directories ===
hdfs dfs -mkdir -p /flood_prediction/raw
hdfs dfs -mkdir -p /flood_prediction/processed
hdfs dfs -mkdir -p /flood_prediction/analytics

echo === [3/4] Ingesting kerala.csv to HDFS Raw Storage ===
if exist "data\raw\kerala.csv" (
    hdfs dfs -put -f data\raw\kerala.csv /flood_prediction/raw/kerala.csv
) else if exist "kerala.csv" (
    hdfs dfs -put -f kerala.csv /flood_prediction/raw/kerala.csv
) else (
    echo [ERROR] kerala.csv does not exist.
    exit /b 1
)

echo === [4/4] Verifying File in HDFS ===
hdfs dfs -ls -h /flood_prediction/raw/
echo Done! HDFS storage initialized.
