# Real recording: VHS runs these commands in a real shell from the repo root and films the terminal.
# Run from the repo root: vhs demo/tapes/api.tape
Output demo/video/public/clips/api.mp4
Set Shell "bash"
Set FontFamily "Menlo"
Set FontSize 19
Set Width 940
Set Height 650
Set Padding 22
Set Framerate 30
Set TypingSpeed 25ms
Set Theme { "name": "digest", "black": "#1F1E1B", "red": "#E07A5F", "green": "#8FBF8F", "yellow": "#E9C46A", "blue": "#9DC0E3", "magenta": "#C3A6D8", "cyan": "#8CC7C7", "white": "#E8E5DE", "brightBlack": "#97928A", "brightRed": "#E07A5F", "brightGreen": "#8FBF8F", "brightYellow": "#E9C46A", "brightBlue": "#9DC0E3", "brightMagenta": "#C3A6D8", "brightCyan": "#8CC7C7", "brightWhite": "#FFFFFF", "background": "#1F1E1B", "foreground": "#E8E5DE", "selection": "#3A3833", "cursor": "#9DC0E3" }

Hide
Type "export BASH_SILENCE_DEPRECATION_WARNING=1 PS1='$ ' && source .venv/bin/activate && clear"
Enter
Sleep 1s
Type "uvicorn newsdigest.api:app --port 8765 > /dev/null 2>&1 & sleep 3 && clear"
Enter
Sleep 4s
Show
Sleep 300ms
Type "curl -s -X POST 'localhost:8765/editions/generate?offline=true' | jq '{edition_id, mode, published: .run_stats.items_published, needs_review: .run_stats.needs_review}'"
Sleep 300ms
Enter
Sleep 2500ms
Type "curl -s 'localhost:8765/editions/latest?format=md' | head -9"
Sleep 300ms
Enter
Sleep 16s
Hide
Type "kill %1"
Enter
