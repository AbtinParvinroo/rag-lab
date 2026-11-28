"""Repeatable local job-store benchmark; emits JSON measurements, not SLO claims."""
from __future__ import annotations
import argparse, json, statistics, tempfile, time, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rcag.execution.job_store import SQLiteJobStore, DurableJobWorker

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--jobs', type=int, default=1000)
    parser.add_argument('--max-attempts', type=int, default=1)
    parser.add_argument('--output', type=Path, default=None)
    args=parser.parse_args()
    if not 1 <= args.jobs <= 1_000_000: parser.error('--jobs must be between 1 and 1000000')
    if not 1 <= args.max_attempts <= 100: parser.error('--max-attempts must be between 1 and 100')
    with tempfile.TemporaryDirectory(prefix='rcag-job-bench-') as temp:
        store=SQLiteJobStore(Path(temp)/'jobs.sqlite3')
        for i in range(args.jobs): store.submit({'sequence':i},max_attempts=args.max_attempts)
        worker=DurableJobWorker(store,lambda payload,ctx:{'sequence':payload['sequence']},base_retry_delay=0,max_retry_delay=0)
        latencies=[]; started=time.perf_counter()
        while True:
            before=time.perf_counter(); result=worker.run_once()
            if result is None: break
            latencies.append(time.perf_counter()-before)
        elapsed=time.perf_counter()-started
        report={'benchmark':'sqlite_job_store_single_worker','jobs_submitted':args.jobs,'jobs_processed':len(latencies),'elapsed_seconds':elapsed,'throughput_jobs_per_second':len(latencies)/elapsed if elapsed else None,'latency_seconds':{'p50':statistics.median(latencies) if latencies else 0,'p95':sorted(latencies)[max(0,int(len(latencies)*0.95)-1)] if latencies else 0,'max':max(latencies,default=0)},'environment':'local measurement; not a production SLO or multi-host benchmark'}
        text=json.dumps(report,indent=2)+'\n'
        if args.output: args.output.write_text(text,encoding='utf-8')
        print(text,end='')
if __name__=='__main__': main()
