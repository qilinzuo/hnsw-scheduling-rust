/// Logical operations for one successful query. Counts are not CPU timings.
/// All stages include the work performed even when top_k is zero, preserving
/// the prototype's existing behavior. Construction/deletion are not counted.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct QueryStats {
    pub distance_evaluations: u64,
    pub upper_distance_evaluations: u64,
    /// Legacy final re-scoring; zero when reusing the search-stage scores.
    pub final_distance_evaluations: u64,
    /// records.get calls, including misses (distance counts exclude misses).
    pub record_lookups: u64,
    /// Layer-membership checks and adjacency retrievals, not individual hash probes.
    pub adjacency_lookups: u64,
    pub upper_neighbor_visits: u64,
    pub bottom_neighbor_visits: u64,
    /// Bottom-layer visited.insert attempts; the initial seed is excluded.
    pub visited_checks: u64,
    /// Visited-table capacity increases during this query, including the seed.
    /// Reservation before entry is not counted as an in-query increase.
    pub visited_capacity_growths: u64,
    /// Retained capacity at query completion, even for an empty index.
    pub visited_capacity: u64,
    /// Bottom-layer discovered nodes, including the initial seed.
    pub newly_visited_nodes: u64,
    pub candidate_pushes: u64,
    /// Includes a popped candidate that triggers early termination.
    pub candidate_pops: u64,
    /// Candidates whose adjacency list was actually expanded.
    pub expanded_nodes: u64,
    /// Accepted neighbors; the initial seed is excluded.
    pub result_admissions: u64,
    /// Legacy full-vector prune sorts; zero for the bounded result heap.
    pub prune_calls: u64,
    /// Sum of input lengths across prune sorts, not comparison count.
    pub prune_input_items: u64,
    pub worst_score_calls: u64,
    /// Number of score elements inspected to obtain the worst score.
    /// The tail-read implementation inspects at most one per call.
    pub worst_score_items: u64,
    /// Result-heap pushes including the initial seed, excluding final extraction.
    pub result_heap_pushes: u64,
    /// Capacity evictions only; final extraction does not increment this count.
    pub result_heap_pops: u64,
    pub candidate_output_sort_items: u64,
    /// Legacy second output sort; zero when returning already ordered candidates.
    pub final_sort_items: u64,
}
