-- Run against a single-process E3 Nsight SQLite export.
-- Time is in ns in the database. Exclude the edges before the first and after the last kernel.
WITH ranges AS (
    SELECT COALESCE(n.text, s.value) AS request, n.start, n.end
    FROM NVTX_EVENTS n LEFT JOIN StringIds s ON s.id = n.textId
    WHERE COALESCE(n.text, s.value) LIKE 'e3/inference/%' AND n.end IS NOT NULL
), launches AS (
    SELECT a.correlationId, MIN(a.start) AS host_start
    FROM CUPTI_ACTIVITY_KIND_RUNTIME a JOIN StringIds s ON s.id = a.nameId
    WHERE s.value LIKE '%LaunchKernel%'
    GROUP BY a.correlationId
    HAVING COUNT(*) = 1
), kernels AS (
    SELECT r.request, r.start AS request_start, k.start AS gpu_start, a.host_start,
           MAX(k.end) OVER (
               PARTITION BY r.request ORDER BY k.start, k.end, k.rowid
               ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
           ) AS previous_gpu_end
    FROM ranges r JOIN CUPTI_ACTIVITY_KIND_KERNEL k ON k.start >= r.start AND k.end <= r.end
    LEFT JOIN launches a ON a.correlationId = k.correlationId
)
SELECT request, COUNT(*) AS kernels, COUNT(host_start) AS matched_launches,
       SUM(CASE WHEN gpu_start > previous_gpu_end THEN gpu_start - previous_gpu_end ELSE 0 END)
           / 1e6 AS inter_kernel_gap_ms,
       CASE WHEN COUNT(host_start) = COUNT(*) THEN
           SUM(CASE WHEN gpu_start > previous_gpu_end
                    THEN MAX(0, MIN(host_start, gpu_start) - previous_gpu_end) ELSE 0 END) / 1e6
       END AS gap_before_next_launch_ms
FROM kernels GROUP BY request ORDER BY MIN(request_start);
