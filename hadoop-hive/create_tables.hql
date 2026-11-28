-- =============================================================================
-- Apache Hive Schema Definition: Kerala Flood Prediction Project
-- Database: flood_db
-- =============================================================================

-- Step 1: Create Hive Database
CREATE DATABASE IF NOT EXISTS flood_db
COMMENT 'Kerala Historical Rainfall and Flood Category Database'
LOCATION '/flood_prediction/hive_warehouse/flood_db.db';

USE flood_db;

-- Step 2: Drop existing tables if re-running
DROP TABLE IF EXISTS kerala_rainfall_raw;
DROP TABLE IF EXISTS kerala_rainfall_analytics;
DROP TABLE IF EXISTS kerala_flood_summary;

-- Step 3: Create External Table Mapping to HDFS Raw Storage
-- Location points to HDFS directory /flood_prediction/raw/
CREATE EXTERNAL TABLE IF NOT EXISTS kerala_rainfall_raw (
    subdivision         STRING          COMMENT 'Meteorological Sub-division (KERALA)',
    `year`              INT             COMMENT 'Observation Year (1901-2018)',
    jan                 DOUBLE          COMMENT 'January Rainfall (mm)',
    feb                 DOUBLE          COMMENT 'February Rainfall (mm)',
    mar                 DOUBLE          COMMENT 'March Rainfall (mm)',
    apr                 DOUBLE          COMMENT 'April Rainfall (mm)',
    may                 DOUBLE          COMMENT 'May Rainfall (mm)',
    jun                 DOUBLE          COMMENT 'June Rainfall (mm)',
    jul                 DOUBLE          COMMENT 'July Rainfall (mm)',
    aug                 DOUBLE          COMMENT 'August Rainfall (mm)',
    sep                 DOUBLE          COMMENT 'September Rainfall (mm)',
    oct                 DOUBLE          COMMENT 'October Rainfall (mm)',
    nov                 DOUBLE          COMMENT 'November Rainfall (mm)',
    dec                 DOUBLE          COMMENT 'December Rainfall (mm)',
    annual_rainfall     DOUBLE          COMMENT 'Total Annual Rainfall (mm)',
    floods              STRING          COMMENT 'Historical Flood Label (YES or NO)'
)
ROW FORMAT DELIMITED
FIELDS TERMINATED BY ','
STORED AS TEXTFILE
LOCATION '/flood_prediction/raw/'
TBLPROPERTIES (
    "skip.header.line.count"="1",
    "serialization.null.format"=""
);

-- Step 4: Create Optimized Managed Table Stored as ORC
-- High-performance columnar storage with calculated seasonal aggregates
CREATE TABLE IF NOT EXISTS kerala_rainfall_analytics (
    `year`              INT,
    jan                 DOUBLE,
    feb                 DOUBLE,
    mar                 DOUBLE,
    apr                 DOUBLE,
    may                 DOUBLE,
    jun                 DOUBLE,
    jul                 DOUBLE,
    aug                 DOUBLE,
    sep                 DOUBLE,
    oct                 DOUBLE,
    nov                 DOUBLE,
    dec                 DOUBLE,
    annual_rainfall     DOUBLE,
    monsoon_rainfall    DOUBLE          COMMENT 'June through September Rainfall (mm)',
    pre_monsoon         DOUBLE          COMMENT 'March through May Rainfall (mm)',
    post_monsoon        DOUBLE          COMMENT 'October through December Rainfall (mm)',
    winter_rainfall     DOUBLE          COMMENT 'January and February Rainfall (mm)',
    floods              STRING,
    flood_binary        INT             COMMENT 'Binary Encoded: 0 for NO, 1 for YES'
)
STORED AS ORC
TBLPROPERTIES (
    "orc.compress"="SNAPPY",
    "transactional"="false"
);

-- Step 5: Materialized Flood Summary Table
CREATE TABLE IF NOT EXISTS kerala_flood_summary (
    flood_status        STRING,
    total_years         BIGINT,
    pct_of_total        DOUBLE,
    avg_annual_rain_mm  DOUBLE,
    std_annual_rain_mm  DOUBLE,
    min_annual_rain_mm  DOUBLE,
    max_annual_rain_mm  DOUBLE,
    avg_monsoon_rain_mm DOUBLE
)
STORED AS ORC;
