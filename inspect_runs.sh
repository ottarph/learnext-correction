
echo "\n$(date +%Y.%m.%d-%H:%M): Running inspect_runs_random.py\n"
PYTHONPATH=. python3 inspect_runs_random.py

echo "\n$(date +%Y.%m.%d-%H:%M): Running inspect_runs_mask.py\n"
PYTHONPATH=. python3 inspect_runs_mask.py

echo "\n$(date +%Y.%m.%d-%H:%M): Running inspect_runs_depth.py\n"
PYTHONPATH=. python3 inspect_runs_depth.py
