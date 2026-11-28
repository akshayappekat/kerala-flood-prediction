-- =============================================================================
-- Apache Hive Analytical Queries for Kerala Rainfall and Flood Analysis
-- Database: flood_db
-- =============================================================================

USE flood_db;

-- -----------------------------------------------------------------------------
-- Query 1: Total Number of Historical Records
-- Purpose: Verifies dataset ingestion record count from HDFS into Hive table.
-- -----------------------------------------------------------------------------
SELECT COUNT(*) AS total_records FROM kerala_rainfall_raw;

-- -----------------------------------------------------------------------------
-- Query 2: Minimum and Maximum Year in the Record
-- Purpose: Identifies temporal boundaries of historical meteorological monitoring.
-- -----------------------------------------------------------------------------
SELECT 
    MIN(`year`) AS earliest_year,
    MAX(`year`) AS latest_year,
    (MAX(`year`) - MIN(`year`) + 1) AS total_years_span
FROM kerala_rainfall_raw;

-- -----------------------------------------------------------------------------
-- Query 3: Average Monthly Rainfall across the 118-Year Horizon
-- Purpose: Establishes climatological baseline means for each calendar month.
-- -----------------------------------------------------------------------------
SELECT 
    ROUND(AVG(jan), 2) AS avg_jan_mm,
    ROUND(AVG(feb), 2) AS avg_feb_mm,
    ROUND(AVG(mar), 2) AS avg_mar_mm,
    ROUND(AVG(apr), 2) AS avg_apr_mm,
    ROUND(AVG(may), 2) AS avg_may_mm,
    ROUND(AVG(jun), 2) AS avg_jun_mm,
    ROUND(AVG(jul), 2) AS avg_jul_mm,
    ROUND(AVG(aug), 2) AS avg_aug_mm,
    ROUND(AVG(sep), 2) AS avg_sep_mm,
    ROUND(AVG(oct), 2) AS avg_oct_mm,
    ROUND(AVG(nov), 2) AS avg_nov_mm,
    ROUND(AVG(dec), 2) AS avg_dec_mm
FROM kerala_rainfall_raw;

-- -----------------------------------------------------------------------------
-- Query 4: Average Annual Rainfall in Kerala
-- Purpose: Measures the long-term historical average precipitation baseline.
-- -----------------------------------------------------------------------------
SELECT 
    ROUND(AVG(annual_rainfall), 2) AS mean_annual_rainfall_mm,
    ROUND(STDDEV_POP(annual_rainfall), 2) AS std_annual_rainfall_mm
FROM kerala_rainfall_raw;

-- -----------------------------------------------------------------------------
-- Query 5: Maximum Annual Rainfall Recorded (Wettest Year in History)
-- Purpose: Pinpoints the peak deluge year in Kerala's historical record.
-- -----------------------------------------------------------------------------
SELECT 
    `year`,
    annual_rainfall AS max_recorded_rainfall_mm,
    floods AS flood_label
FROM kerala_rainfall_raw
ORDER BY annual_rainfall DESC
LIMIT 1;

-- -----------------------------------------------------------------------------
-- Query 6: Minimum Annual Rainfall Recorded (Driest / Drought Deficit Year)
-- Purpose: Pinpoints the lowest annual rainfall year on record.
-- -----------------------------------------------------------------------------
SELECT 
    `year`,
    annual_rainfall AS min_recorded_rainfall_mm,
    floods AS flood_label
FROM kerala_rainfall_raw
ORDER BY annual_rainfall ASC
LIMIT 1;

-- -----------------------------------------------------------------------------
-- Query 7: Number of Historical YES Flood Records
-- Purpose: Counts total years classified as historical flood events.
-- -----------------------------------------------------------------------------
SELECT COUNT(*) AS total_flood_years_yes 
FROM kerala_rainfall_raw 
WHERE TRIM(UPPER(floods)) = 'YES';

-- -----------------------------------------------------------------------------
-- Query 8: Number of Historical NO Flood Records
-- Purpose: Counts total non-flood baseline years.
-- -----------------------------------------------------------------------------
SELECT COUNT(*) AS total_non_flood_years_no 
FROM kerala_rainfall_raw 
WHERE TRIM(UPPER(floods)) = 'NO';

-- -----------------------------------------------------------------------------
-- Query 9: Complete Flood-Category Distribution and Percentages
-- Purpose: Analyzes class distribution to evaluate balance and baseline prevalence.
-- -----------------------------------------------------------------------------
SELECT 
    TRIM(UPPER(floods)) AS flood_category,
    COUNT(*) AS record_count,
    ROUND(COUNT(*) * 100.0 / 118.0, 2) AS percentage_of_total
FROM kerala_rainfall_raw
GROUP BY TRIM(UPPER(floods));

-- -----------------------------------------------------------------------------
-- Query 10: Average Annual Rainfall Grouped by Flood Category
-- Purpose: Quantifies precipitation surplus between flood and non-flood years.
-- -----------------------------------------------------------------------------
SELECT 
    TRIM(UPPER(floods)) AS flood_category,
    COUNT(*) AS total_years,
    ROUND(AVG(annual_rainfall), 2) AS avg_annual_rainfall_mm,
    ROUND(STDDEV_POP(annual_rainfall), 2) AS std_annual_rainfall_mm,
    ROUND(MIN(annual_rainfall), 2) AS min_annual_rainfall_mm,
    ROUND(MAX(annual_rainfall), 2) AS max_annual_rainfall_mm,
    ROUND(AVG(jun + jul + aug + sep), 2) AS avg_monsoon_rainfall_mm
FROM kerala_rainfall_raw
GROUP BY TRIM(UPPER(floods));

-- -----------------------------------------------------------------------------
-- Query 11: Historical Rainfall Trends (Decadal Aggregations)
-- Purpose: Evaluates multi-decadal rainfall patterns and flood frequency.
-- -----------------------------------------------------------------------------
SELECT 
    FLOOR(`year` / 10) * 10 AS decade_start,
    COUNT(*) AS total_years_in_decade,
    ROUND(AVG(annual_rainfall), 2) AS avg_decadal_rainfall_mm,
    SUM(CASE WHEN TRIM(UPPER(floods)) = 'YES' THEN 1 ELSE 0 END) AS flood_years_count,
    ROUND(SUM(CASE WHEN TRIM(UPPER(floods)) = 'YES' THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 1) AS flood_frequency_pct
FROM kerala_rainfall_raw
GROUP BY FLOOR(`year` / 10) * 10
ORDER BY decade_start ASC;

-- -----------------------------------------------------------------------------
-- Query 12: Extreme Rainfall Outliers (Catastrophic Deluge vs Severe Deficit)
-- Purpose: Identifies years with annual rainfall exceeding 3,500 mm or under 2,200 mm.
-- -----------------------------------------------------------------------------
SELECT 
    `year`,
    annual_rainfall AS rainfall_mm,
    floods,
    CASE 
        WHEN annual_rainfall >= 3500 THEN 'EXTREME FLOOD DELUGE (>3500mm)'
        WHEN annual_rainfall <= 2200 THEN 'CRITICAL RAINFALL DEFICIT (<2200mm)'
        ELSE 'MODERATE / NORMAL'
    END AS rainfall_classification
FROM kerala_rainfall_raw
WHERE annual_rainfall >= 3500 OR annual_rainfall <= 2200
ORDER BY annual_rainfall DESC;

-- -----------------------------------------------------------------------------
-- Query 13: Populate Managed Analytics and Summary Tables
-- Purpose: Materializes processed features for downstream ML and API consumption.
-- -----------------------------------------------------------------------------
INSERT OVERWRITE TABLE kerala_rainfall_analytics
SELECT 
    `year`,
    jan, feb, mar, apr, may, jun, jul, aug, sep, oct, nov, dec,
    annual_rainfall,
    ROUND(jun + jul + aug + sep, 2) AS monsoon_rainfall,
    ROUND(mar + apr + may, 2) AS pre_monsoon,
    ROUND(oct + nov + dec, 2) AS post_monsoon,
    ROUND(jan + feb, 2) AS winter_rainfall,
    TRIM(UPPER(floods)) AS floods,
    CASE WHEN TRIM(UPPER(floods)) = 'YES' THEN 1 ELSE 0 END AS flood_binary
FROM kerala_rainfall_raw
ORDER BY `year` ASC;

INSERT OVERWRITE TABLE kerala_flood_summary
SELECT 
    TRIM(UPPER(floods)) AS flood_status,
    COUNT(*) AS total_years,
    ROUND(COUNT(*) * 100.0 / 118.0, 2) AS pct_of_total,
    ROUND(AVG(annual_rainfall), 2) AS avg_annual_rain_mm,
    ROUND(STDDEV_POP(annual_rainfall), 2) AS std_annual_rain_mm,
    ROUND(MIN(annual_rainfall), 2) AS min_annual_rain_mm,
    ROUND(MAX(annual_rainfall), 2) AS max_annual_rain_mm,
    ROUND(AVG(jun + jul + aug + sep), 2) AS avg_monsoon_rain_mm
FROM kerala_rainfall_raw
GROUP BY TRIM(UPPER(floods));
