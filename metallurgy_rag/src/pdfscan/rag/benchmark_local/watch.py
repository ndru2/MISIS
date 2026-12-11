"""One-off supervisor for an already running benchmark: reports and service cleanup.

This is a local process, not a scheduled automation. It sends no messages.
"""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import subprocess
import sys
import time

from .protocol import atomic_json
from .report import collect, write_html, write_canvas


def alive(pid, out):
    result = subprocess.run(['ps','-p',str(pid),'-o','command='],capture_output=True,text=True)
    return result.returncode==0 and 'benchmark_local.run' in result.stdout and str(out) in result.stdout


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pid',type=int);p.add_argument('--out',required=True)
    p.add_argument('--canvas');p.add_argument('--restore-services',action='store_true')
    p.add_argument('--main-selection')
    args=p.parse_args();out=Path(args.out)
    worker=None;attempt=0;worker_log=None
    def spawn():
        nonlocal worker_log,attempt
        worker_log=(out/'run.log').open('a')
        command=[sys.executable,'-m','pdfscan.rag.benchmark_local.run','--out',str(out),'--dataset','all']
        if args.main_selection:command.extend(['--main-selection',args.main_selection])
        child=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=worker_log,stderr=subprocess.STDOUT)
        (out/'worker.pid').write_text(str(child.pid));attempt+=1
        return child
    if args.pid is None:
        worker=spawn();args.pid=worker.pid
    keep_awake=subprocess.Popen(['/usr/bin/caffeinate','-i','-w',str(args.pid)])
    previous=-1
    while True:
        running=worker.poll() is None if worker else alive(args.pid,args.out)
        report=collect(out)
        # Resume exact cached requests after a bounded transient failure; never undo a stop signal.
        if not running and worker and not report['complete'] and worker.returncode not in (-2,-15,130,143) and attempt<3:
            if keep_awake.poll() is None:keep_awake.terminate()
            worker_log.close();worker=spawn();args.pid=worker.pid
            keep_awake=subprocess.Popen(['/usr/bin/caffeinate','-i','-w',str(args.pid)])
            running=True
        if report['completed_cases']!=previous or not running:
            atomic_json(out/'analysis.json',report);write_html(out,report)
            if args.canvas and report['aggregates']:write_canvas(args.canvas,report)
            previous=report['completed_cases']
            print({'running':running,'completed':previous,'expected':report['expected_cases']},flush=True)
        atomic_json(out/'job_status.json',{'running':running,'pid':args.pid,'updated_at':datetime.now(timezone.utc).isoformat(),
            'completed_cases':report['completed_cases'],'expected_cases':report['expected_cases'],
            'worker_attempt':attempt if worker else None,
            'state':'running' if running else 'complete' if report['complete'] else 'incomplete'})
        if not running:break
        time.sleep(30)
    if args.restore_services:
        # These two existing services were stopped before this task; no other containers touched.
        result=subprocess.run(['docker','stop','metallurgy_rag-neo4j-1','metallurgy_rag-qdrant-1'],capture_output=True,text=True,timeout=60)
        atomic_json(out/'service_cleanup.json',{'exit_code':result.returncode,'stdout':result.stdout,'stderr':result.stderr})
    if keep_awake.poll() is None:keep_awake.terminate()
    if worker_log:worker_log.close()


if __name__=='__main__':main()
