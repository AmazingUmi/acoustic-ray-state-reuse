#!/bin/sh
# Starts a command detached from the terminal/SSH session so a dropped
# connection does not stop it, and lets a later session attach to it.
#   job.sh start                launch the shell command read from stdin, detached (refuses while a job is running)
#   job.sh wait                 follow the log until the job ends; exit with its status
#   job.sh status               print state, progress and the last log line
#   job.sh idle                 exit 0 when no job is running (check before starting a new job)
# State lives in $JOB_DIR (fixed; each start replaces the previous job's files).
set -u
JOB_DIR=${JOB_DIR:-runs/job}
pid_file=$JOB_DIR/pid
exit_file=$JOB_DIR/exit
log_file=$JOB_DIR/run.log

is_running() {
    [ -f "$pid_file" ] && [ ! -f "$exit_file" ] && kill -0 "$(cat "$pid_file")" 2>/dev/null
}

case "${1:-}" in
    start)
        mkdir -p "$JOB_DIR"
        if is_running; then
            echo "A job is already running (pid $(cat "$pid_file")); use wait to attach." >&2
            exit 3
        fi
        cat > "$JOB_DIR/cmd.tmp"
        [ -s "$JOB_DIR/cmd.tmp" ] || { echo 'job.sh start: command required on stdin' >&2; exit 2; }
        rm -f "$pid_file" "$exit_file" "$JOB_DIR/progress.txt" "$JOB_DIR/progress.json"
        mv "$JOB_DIR/cmd.tmp" "$JOB_DIR/cmd"
        : > "$log_file"
        # setsid: new session, immune to the SIGHUP sent when the SSH session closes.
        # The wrapper records the exit status atomically once the command finishes.
        setsid nohup sh -c 'status=0; sh "$0/cmd" || status=$?; echo "$status" > "$0/exit.tmp"; mv "$0/exit.tmp" "$0/exit"' \
            "$JOB_DIR" </dev/null >"$log_file" 2>&1 &
        echo $! > "$pid_file"
        echo "Started detached job (pid $!); log: $log_file"
        ;;
    wait)
        [ -f "$pid_file" ] || { echo 'No job has been started.' >&2; exit 4; }
        tail -n 20 -F "$log_file" 2>/dev/null &
        tail_pid=$!
        trap 'kill "$tail_pid" 2>/dev/null' EXIT
        while is_running; do sleep 5; done
        sleep 1 # let tail flush the final lines
        if [ -f "$exit_file" ]; then
            exit "$(cat "$exit_file")"
        fi
        echo 'Job ended without recording an exit status (killed or host restarted).' >&2
        exit 5
        ;;
    status)
        if is_running; then echo "state: running (pid $(cat "$pid_file"))"
        elif [ -f "$exit_file" ]; then echo "state: finished, exit $(cat "$exit_file")"
        elif [ -f "$pid_file" ]; then echo 'state: ended without exit status'
        else echo 'state: no job'; exit 0; fi
        # The run writes progress.txt (counts, ETA, current execution) next to the job files.
        if [ -f "$JOB_DIR/progress.txt" ]; then
            cat "$JOB_DIR/progress.txt"
            if is_running; then
                modified=$(stat -c %Y "$JOB_DIR/progress.txt" 2>/dev/null || stat -f %m "$JOB_DIR/progress.txt")
                age=$(( $(date +%s) - modified ))
                # An execution that is alive refreshes the file every 10 s.
                [ "$age" -gt 120 ] && echo "WARNING: progress not updated for ${age} s (a stuck process, or the run is between steps)"
            fi
        else
            echo 'progress: not reported yet'
        fi
        [ -f "$log_file" ] && echo "last log line: $(tail -n 1 "$log_file")"
        ;;
    idle)
        if is_running; then echo 'A job is running; wait for it to finish first.' >&2; exit 3; fi
        ;;
    *)
        echo 'Usage: job.sh start (command on stdin) | wait | status | idle' >&2
        exit 2
        ;;
esac
