import { keepPreviousData, useMutation, useQuery, useQueryClient } from "@tanstack/react-query";

import { api, type CreateJobInput } from "./client";
import type { Job } from "./types";

const ACTIVE: Job["status"][] = ["pending", "running"];

export const useMethods = () => useQuery({ queryKey: ["methods"], queryFn: api.methods, staleTime: 60_000 });
export const useHealth = () => useQuery({ queryKey: ["health"], queryFn: api.health, refetchInterval: 30_000, retry: 1 });
export const useBenchmark = () => useQuery({ queryKey: ["benchmark"], queryFn: api.benchmark });
export const useSummary = () => useQuery({ queryKey: ["summary"], queryFn: api.summary });

/** Polls every second while the job is pending or running, then stops. */
export const useJob = (id: string | undefined) =>
  useQuery({
    queryKey: ["job", id],
    queryFn: () => api.getJob(id as string),
    enabled: Boolean(id),
    refetchInterval: (query) => {
      const status = query.state.data?.status;
      return status && ACTIVE.includes(status) ? 1000 : false;
    },
  });

export const useJobs = (query: { limit: number; offset: number; method?: string; status?: string }) =>
  useQuery({ queryKey: ["jobs", query], queryFn: () => api.listJobs(query), placeholderData: keepPreviousData });

export function useCreateJob() {
  const client = useQueryClient();
  return useMutation({
    mutationFn: (input: CreateJobInput) => api.createJob(input),
    onSuccess: (job) => {
      client.setQueryData(["job", job.id], job);
      void client.invalidateQueries({ queryKey: ["jobs"] });
      void client.invalidateQueries({ queryKey: ["summary"] });
    },
  });
}

export function useDeleteJob() {
  const client = useQueryClient();
  return useMutation({
    mutationFn: (id: string) => api.deleteJob(id),
    onSuccess: () => {
      void client.invalidateQueries({ queryKey: ["jobs"] });
      void client.invalidateQueries({ queryKey: ["summary"] });
    },
  });
}
