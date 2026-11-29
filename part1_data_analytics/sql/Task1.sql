/* ============================================================   Capstone Part 1 – Task 1.1: Load and verify the dataset   Dataset: Metro_Interstate_Traffic_Volume.csv   Created by: Quek Li Qin Johny   ============================================================ */
/* Rename the imported table to a shorter name for use in all   subsequent queries. */
--ALTER TABLE Metro_Interstate_Traffic_Volume--RENAME TO traffic;  
/* Query 1: Row count   Confirms all records were imported. Expected: 48,204 rows.   (48,205 would mean the header row was imported as data.) */
SELECT    COUNT(*) AS total_rowsFROM    traffic;-- Result: 48204
/* Query 2: Sample of records   Confirms all 9 columns are present and values sit in the   correct columns. */
SELECT    holiday,    temp,    rain_1h,    snow_1h,    clouds_all,    weather_main,    weather_description,    date_time,    traffic_volumeFROM    trafficLIMIT 10;-- Result: 10 rows returned. all 9 columns are present and correct. 
-- Check done for numbers in numeric fields such as temp, rain_1h, snow_1h and text in text fields such as holiday, weather_main, weather_description.
/* Query 3: Date range   Confirms the time span of the data. Note whether the first and   last years are complete, as this affects the annual comparison   in Task 1.2. */
SELECT    MIN(date_time) AS earliest_record,    MAX(date_time) AS latest_recordFROM    traffic;-- Result: Earliest record is 02 Oct 2012. Latest record is 30 Sep 2018. 
/* Query 4: Date format check   Confirms date_time is stored in a format SQLite's date functions   can read, so the year can be extracted for Tasks 1.2 and 1.3. */
SELECT    date_time,    strftime('%Y', date_time) AS yearFROM    trafficLIMIT 5;-- Result: Checked that year can be extracted from the date_time format.
 /* ============================================================
   Capstone Part 1 – Task 1.2: Load and verify the dataset
   Dataset: Metro_Interstate_Traffic_Volume.csv
   Created by: Quek Li Qin Johny
   ============================================================ */
/* Year-on-year change from 2012 to 2017, with duplicated data rows (date_time) removed.
Average hourly volume was calculated as the hours in each year are different, and therefore direct comparison of total volume would be biased. */
	
WITH yearly AS (
    SELECT
        strftime('%Y', date_time)  AS year,
        COUNT(*)                   AS unique_hours,
        SUM(traffic_volume)        AS total_volume,
        AVG(traffic_volume)        AS avg_hourly_volume
    FROM
        (
            SELECT DISTINCT
                date_time,
                traffic_volume
            FROM
                traffic
        ) AS unique_hours_table
    WHERE
        strftime('%Y', date_time) BETWEEN '2012' AND '2017'
    GROUP BY
        year
)
SELECT
    year,
    unique_hours,
    total_volume,
    total_volume - LAG(total_volume) OVER (ORDER BY year)
        AS change_total,
    ROUND(100.0 * (total_volume - LAG(total_volume) OVER (ORDER BY year))
        / LAG(total_volume) OVER (ORDER BY year), 1)
        AS pct_change_total,
    ROUND(avg_hourly_volume)  AS avg_hourly_volume,
    ROUND(avg_hourly_volume - LAG(avg_hourly_volume) OVER (ORDER BY year))
        AS change_avg,
    ROUND(100.0 * (avg_hourly_volume - LAG(avg_hourly_volume) OVER (ORDER BY year))
        / LAG(avg_hourly_volume) OVER (ORDER BY year), 1)
        AS pct_change_avg
FROM
    yearly
ORDER BY
    year;

/* 	
	Result:
	When comparing total volume, 2013, 2016, and 2017 have increased traffic while 2014 and 2015 have decreased traffic.
	When comparing average hourly volume (which is more fair), 2013 and 2017 have increased traffic while 2014, 2015 and 2016 have decreased traffic. 
	
	Change between years are calculated in the output table.
	
	Observations on the traffice volume trends:
	1. The larger the unique hours, the larger the total_volume. 
	2. Average hourly traffic decreased for 3 years, from 2014 to 2016, then increased in 2017.	
*/

/* ============================================================
   Task 1.3: Analyse temperature around holidays
   Compares temperature on New Year's Day and Labor Day for
   2015, 2016 and 2017, with traffic volume included to assess
   whether temperature changes are relevant to traffic.
   ============================================================

   Approach and assumptions:
   - Whole-day analysis: the holiday label only appears on the
     00:00 row of each holiday, so all hours on each holiday
     date are selected using the date part of date_time.
   - New Year's Day 2017 uses the calendar date (1 Jan) for the
     year-on-year comparison. The dataset labels the observed
     federal holiday (Mon 2 Jan), as 1 Jan fell on a Sunday.
   - 2 Jan 2017 (observed holiday) is included as a supplementary
     row to compare a holiday weekday against the Sunday calendar
     date. It is not part of the year-on-year comparison.
   - New Year's Day 2015 has no data.
   - Duplicate hours are removed. Temperature and traffic volume
     are identical across duplicates on these dates.
   - Temperature converted from Kelvin to Celsius (K - 273.15).
*/
	
SELECT
    CASE
        WHEN date(date_time) = '2017-01-02' THEN 'New Years Day (observed)'
        WHEN strftime('%m', date_time) = '01' THEN 'New Years Day'
        ELSE 'Labor Day'
    END                                  AS holiday_name,
    strftime('%Y', date_time)            AS year,
    date(date_time)                      AS holiday_date,
    COUNT(*)                             AS hours_recorded,
    ROUND(AVG(temp) - 273.15, 1)         AS avg_temp_c,
    ROUND(MIN(temp) - 273.15, 1)         AS min_temp_c,
    ROUND(MAX(temp) - 273.15, 1)         AS max_temp_c,
    ROUND(AVG(traffic_volume))           AS avg_hourly_traffic
FROM
    (
        SELECT DISTINCT
            date_time,
            temp,
            traffic_volume
        FROM
            traffic
    ) AS unique_hours_table
WHERE
    date(date_time) IN (
        '2015-01-01', '2016-01-01', '2017-01-01', '2017-01-02',
        '2015-09-07', '2016-09-05', '2017-09-04'
    )
GROUP BY
    holiday_name,
    holiday_date
ORDER BY
    strftime('%m', holiday_date),
    holiday_date;
/* 	Result:
	For New Year's Day
	
	There is no data for New Year's Day in 2015 as it falls within a data gap (Sep 2014 to May 2015). Comparisons are made only between 2016 and 2017.
	
	The average temperature increased by 3.0 °C, from −6.1 °C in 2016 to −3.1 °C in 2017. 
	Average hourly traffic also increased, from 1,832 vehicles in 2016 to 2,128 in 2017. 
	However, this is not reliable evidence of a relationship.
	
	(1) 1 Jan 2016 has only 18 of 24 hours recorded.
	(2) The two days fell on different weekdays (Friday in 2016, Sunday in 2017).
	(3) The observed holiday on Monday 2 Jan 2017 was warmer than 1 Jan 2017 (−1.3 °C vs −3.1 °C) but had slightly lower traffic (2,091 vs 2,128). 
		That is the opposite of what a temperature-driven pattern would predict.

	For Labor day
	
	Average temperature decreased slightly from 22.2 °C in 2015 to 21.9 °C in 2016 (−0.3 °C), 
	then fell more noticeably to 18.1 °C in 2017 (−3.8 °C). 
	Average hourly traffic did not follow the same trend. 
	It decreased from 2,430 in 2015 to 2,152 in 2016, then increased to 2,395 in 2017, rising in the same year that temperature fell the most.
	
	Overall
	
	Across both holidays, there is no consistent relationship between temperature and traffic.
	Temperature and traffic rose together on New Year's Day, but moved in opposite directions on Labor Day and on observed New Year's holiday in 2017.
	These observations are only indicative as there are only a few data points per holiday.
	
*/

