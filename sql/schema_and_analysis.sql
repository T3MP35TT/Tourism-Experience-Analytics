-- Tourism Experience Analytics: queries for database/tourism_analytics.db
-- Train once with `python train.py` before running these queries.
-- Main analytical view/table: fact_visit_enriched
-- Attraction dimension: dim_attraction_catalogue

-- 1. Monthly transaction volume and average rating
SELECT
    VisitYear,
    VisitMonth,
    COUNT(*) AS Transactions,
    ROUND(AVG(Rating), 3) AS AverageRating
FROM fact_visit_enriched
GROUP BY VisitYear, VisitMonth
ORDER BY VisitYear, VisitMonth;

-- 2. Visit-mode distribution and satisfaction
SELECT
    VisitMode,
    COUNT(*) AS Transactions,
    COUNT(DISTINCT UserId) AS UniqueVisitors,
    ROUND(AVG(Rating), 3) AS AverageRating
FROM fact_visit_enriched
GROUP BY VisitMode
ORDER BY Transactions DESC;

-- 3. Most frequently visited attractions
SELECT
    AttractionId,
    Attraction,
    AttractionCategory,
    COUNT(*) AS Interactions,
    COUNT(DISTINCT UserId) AS UniqueVisitors,
    ROUND(AVG(Rating), 3) AS AverageRating
FROM fact_visit_enriched
GROUP BY AttractionId, Attraction, AttractionCategory
ORDER BY Interactions DESC
LIMIT 20;

-- 4. Average rating and volume by attraction category
SELECT
    AttractionCategory,
    COUNT(*) AS Interactions,
    ROUND(AVG(Rating), 3) AS AverageRating,
    COUNT(DISTINCT UserId) AS UniqueVisitors
FROM fact_visit_enriched
GROUP BY AttractionCategory
ORDER BY Interactions DESC;

-- 5. Visitor origin mix by continent and country
SELECT
    Continent,
    Country,
    COUNT(*) AS Transactions,
    COUNT(DISTINCT UserId) AS UniqueVisitors,
    ROUND(AVG(Rating), 3) AS AverageRating
FROM fact_visit_enriched
GROUP BY Continent, Country
ORDER BY Transactions DESC
LIMIT 50;

-- 6. Visit-mode mix by continent
SELECT
    Continent,
    VisitMode,
    COUNT(*) AS Transactions,
    ROUND(100.0 * COUNT(*) /
        SUM(COUNT(*)) OVER (PARTITION BY Continent), 2) AS PercentOfContinent
FROM fact_visit_enriched
GROUP BY Continent, VisitMode
ORDER BY Continent, Transactions DESC;

-- 7. User repeat-visit segmentation
WITH user_activity AS (
    SELECT
        UserId,
        COUNT(DISTINCT TransactionId) AS Visits,
        AVG(Rating) AS AverageRating,
        COUNT(DISTINCT AttractionId) AS DistinctAttractions
    FROM fact_visit_enriched
    GROUP BY UserId
)
SELECT
    CASE
        WHEN Visits = 1 THEN 'One-time visitor'
        WHEN Visits BETWEEN 2 AND 3 THEN 'Repeat visitor'
        ELSE 'Frequent visitor'
    END AS VisitorSegment,
    COUNT(*) AS Users,
    ROUND(AVG(Visits), 2) AS AverageVisits,
    ROUND(AVG(AverageRating), 3) AS AverageRating
FROM user_activity
GROUP BY VisitorSegment
ORDER BY Users DESC;

-- 8. Attraction rating distribution
SELECT
    Attraction,
    COUNT(*) AS InteractionCount,
    ROUND(AVG(Rating), 3) AS AverageRating,
    MIN(Rating) AS MinimumRating,
    MAX(Rating) AS MaximumRating
FROM fact_visit_enriched
GROUP BY AttractionId, Attraction
HAVING COUNT(*) >= 20
ORDER BY AverageRating DESC, InteractionCount DESC;

-- 9. Browse the expanded recommendation catalogue (historical coverage shown separately)
SELECT
    a.AttractionId,
    a.Attraction,
    a.AttractionCategory,
    a.AttractionAddress,
    COALESCE(t.Interactions, 0) AS HistoricalInteractions,
    t.AverageRating
FROM dim_attraction_catalogue a
LEFT JOIN (
    SELECT AttractionId, COUNT(*) AS Interactions, AVG(Rating) AS AverageRating
    FROM fact_visit_enriched
    GROUP BY AttractionId
) t ON a.AttractionId = t.AttractionId
ORDER BY HistoricalInteractions DESC, a.Attraction
LIMIT 100;
