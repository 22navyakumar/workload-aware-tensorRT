-- Count recorded host launch calls separately from GPU kernels inside each labeled request.
-- A CUDA graph can submit many kernels with one host call.
WITH requests AS (
    SELECT COALESCE(n.text, s.value) AS request, n.start, n.end
    FROM NVTX_EVENTS n LEFT JOIN StringIds s ON s.id = n.textId
    WHERE COALESCE(n.text, s.value) LIKE 'e3/inference/%' AND n.end IS NOT NULL
), calls AS (
    SELECT r.request,
           SUM(CASE WHEN s.value LIKE '%LaunchKernel%' THEN 1 ELSE 0 END) AS direct_kernel_launch_calls,
           SUM(CASE WHEN s.value LIKE '%GraphLaunch%' THEN 1 ELSE 0 END) AS graph_launch_calls
    FROM requests r
    LEFT JOIN CUPTI_ACTIVITY_KIND_RUNTIME a ON a.start >= r.start AND a.end <= r.end
    LEFT JOIN StringIds s ON s.id = a.nameId
    GROUP BY r.request
)
SELECT r.request, c.direct_kernel_launch_calls, c.graph_launch_calls, COUNT(k.start) AS kernels,
       SUM(CASE WHEN COALESCE(k.graphNodeId, 0) != 0 OR COALESCE(k.graphId, 0) != 0
                THEN 1 ELSE 0 END) AS kernels_in_graph
FROM requests r JOIN calls c ON c.request = r.request
LEFT JOIN CUPTI_ACTIVITY_KIND_KERNEL k ON k.start >= r.start AND k.end <= r.end
GROUP BY r.request, r.start, c.direct_kernel_launch_calls, c.graph_launch_calls ORDER BY r.start;
