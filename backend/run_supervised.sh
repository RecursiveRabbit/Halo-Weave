#!/bin/bash

# Supervised backend runner - automatically restarts on exit
# This enables the /restart endpoint to work properly

cd "$(dirname "$0")"

echo "Starting supervised backend server..."
echo "Backend will automatically restart when requested."
echo ""

# Activate virtual environment
source venv/bin/activate

# Run backend in a loop - restart on any exit
while true; do
    echo "$(date '+%Y-%m-%d %H:%M:%S') - Starting backend..."
    python main.py

    EXIT_CODE=$?
    echo "$(date '+%Y-%m-%d %H:%M:%S') - Backend exited with code $EXIT_CODE"

    # If exit code is 99, it's an intentional shutdown, don't restart
    if [ $EXIT_CODE -eq 99 ]; then
        echo "Intentional shutdown detected - stopping supervisor"
        break
    fi

    echo "Restarting in 2 seconds..."
    sleep 2
done
