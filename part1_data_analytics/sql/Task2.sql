/* Tasks 2 and 3 preparation: de-duplicated hourly dataset
   One row per unique hour. Some hours appear more than once in the
   raw data because an hour can have several weather records
   (e.g. Rain + Mist):
   - traffic_volume is identical across duplicates, so MAX()
     returns that same value;
   - temp differs in 78 duplicated hours, so the hourly average
     is used;
   - is_clear  = 1 if any record for that hour has weather_main 'Clear';
   - is_cloudy = 1 if any record for that hour has weather_main 'Clouds'.
     7 hours are recorded as both Clear and Clouds and are counted
     in both groups (negligible effect).
   The raw traffic table is left unchanged. Formal cleaning is
   carried out in Part 2. */
DROP VIEW IF EXISTS traffic_unique_hours;

CREATE VIEW traffic_unique_hours AS
SELECT
    date_time,
    ROUND(AVG(temp), 2)            AS temp,
    MAX(traffic_volume)            AS traffic_volume,
    MAX(weather_main = 'Clear')    AS is_clear,
    MAX(weather_main = 'Clouds')   AS is_cloudy
FROM
    traffic
GROUP BY
    date_time;

/* Check: expected 40,575 unique hours */
SELECT
    COUNT(*)        AS unique_hours,
    SUM(is_clear)   AS clear_hours,
    SUM(is_cloudy)  AS cloudy_hours
FROM
    traffic_unique_hours;