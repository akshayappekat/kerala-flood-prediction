-- =============================================================================
-- Apache Hive Analytical Dataset Export Script
-- Database: flood_db
-- =============================================================================

USE flood_db;

-- Export summarized flood statistics to HDFS analytics directory
INSERT OVERWRITE DIRECTORY '/flood_prediction/analytics/flood_summary'
ROW FORMAT DELIMITED
FIELDS TERMINATED BY ','
SELECT * FROM kerala_flood_summary;

-- Export feature-engineered analytical records for Machine Learning training
INSERT OVERWRITE DIRECTORY '/flood_prediction/analytics/ml_dataset'
ROW FORMAT DELIMITED
FIELDS TERMINATED BY ','
SELECT 
    `year`,
    jan, feb, mar, apr, may, jun, jul, aug, sep, oct, nov, dec,
    annual_rainfall,
    monsoon_rainfall,
    flood_binary
FROM kerala_rainfall_analytics
ORDER BY `year` ASC;
