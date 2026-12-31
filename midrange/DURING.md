**Extra option for the experimental Projects client.** This edition adds `--checkpoints during`. It gives priority to states inside a file while the worker reads it and starts protecting the previous file earlier. You still get `tail` by default. The worker used this extra option on six new logs, saving time on both 65K edits. The two policies reused the same number of tokens on the other 16 visits. Timing and cache hits depend on the order of files, their sizes and where the first change occurs.

Once the matching server is running, you can try the option on the bundled logs or your own file.

```bash
cd ~/qwen35/projects-during
RAKE_WAIT_FOR_BUILD=1 RAKE_COOL_GAPS=1 python3 -SB try_projects.py demo --checkpoints during
python3 -SB ask9.py demo --chat --context file.txt --checkpoints during --gaps
```

The bundled ticket exercise uses late edits on three example files. It checks the client plumbing and the retrieved values. The six-file experiment used different logs, changes at fixed positions and follow-up questions. The measured speedup applies to those six files.
