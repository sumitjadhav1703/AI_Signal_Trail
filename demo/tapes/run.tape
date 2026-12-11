# Real recording: VHS runs these commands in a real shell from the repo root and films the terminal.
# Run from the repo root: vhs demo/tapes/run.tape
Output demo/video/public/clips/run.mp4
Set Shell "bash"
Set FontFamily "Menlo"
Set FontSize 20
Set Width 1060
Set Height 684
Set Padding 22
Set Framerate 30
Set TypingSpeed 45ms
Set Theme { "name": "digest", "black": "#1F1E1B", "red": "#E07A5F", "green": "#8FBF8F", "yellow": "#E9C46A", "blue": "#9DC0E3", "magenta": "#C3A6D8", "cyan": "#8CC7C7", "white": "#E8E5DE", "brightBlack": "#97928A", "brightRed": "#E07A5F", "brightGreen": "#8FBF8F", "brightYellow": "#E9C46A", "brightBlue": "#9DC0E3", "brightMagenta": "#C3A6D8", "brightCyan": "#8CC7C7", "brightWhite": "#FFFFFF", "background": "#1F1E1B", "foreground": "#E8E5DE", "selection": "#3A3833", "cursor": "#9DC0E3" }

Hide
Type "export BASH_SILENCE_DEPRECATION_WARNING=1 PS1='$ ' && source .venv/bin/activate && clear"
Enter
Sleep 1s
Show
Sleep 400ms
Type "python -m newsdigest.cli run --offline 2>/dev/null"
Sleep 300ms
Enter
Sleep 27s
