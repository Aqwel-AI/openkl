Terminal workspace
==================

Run ``openkl`` in an interactive terminal, or explicitly use ``openkl ui``.
The green welcome types the OPENKL wordmark one letter at a time, then reveals
a large Welcome to OpenKL greeting and the command hints. The independently versioned
``0.1.0v`` UI title follows the wordmark. Input sits in a rounded
prompt box, with one dim status line underneath. It is a local Python/SQL
workspace; natural-language AI assistance is not implemented.

Commands
--------

.. code-block:: text

   /settings
   /info
   /help
   /device cpu
   /device auto
   /mode python
   /mode sql
   /load "/path/sales data.csv" sales
   /save sales "/path/sales.parquet"
   /datasets
   /inspect sales
   /drop sales
   /vars
   /sql SELECT SUM(amount) AS total FROM sales
   /history
   /clear
   /reset
   /exit

Settings exposes device preference, input mode, CPU reduction threads, preview
rows, and profiling. Use up/down to choose a row, left/right to change it, Enter
to save, or Escape to discard. Unavailable devices cannot be applied.

Keyboard
--------

* Enter runs input; Alt+Enter adds a newline. Tab completes commands/variables
  and simple unquoted load paths.
* F2 opens settings, F3 switches Python/SQL, F4 toggles loaded datasets, and F6
  switches between prompt and conversation for scrolling.
* Ctrl+C stops a running execution and resets its in-memory workspace, or clears
  input while idle. Ctrl+Q closes the interface.

Code runs in a persistent worker process and retains variables between runs.
Reset/cancellation clears variables and loaded datasets; it does not undo files
written by executed code. Code has normal user permissions, not a security
sandbox. Interactive ``input()`` and interactive subprocesses are unsupported.
Synchronize asynchronous work before returning from a run.

History/settings use ``$XDG_STATE_HOME/openkl``, defaulting to
``~/.local/state/openkl``. ``OPENKL_UI_STATE_DIR`` overrides that folder. Device
selection affects future operations, not the placement of existing data.
Recorded actual devices may differ from the preference because of fallback.

The large welcome becomes compact after output; ``/clear`` restores it on a
sufficiently large terminal. Smaller terminals use the compact header.
``/sql`` runs one query without changing the input mode. ``/drop`` removes one
loaded dataset, and ``/save`` writes it to CSV or Parquet. ``/vars`` lists names
kept between runs. ``/history`` shows the latest inputs stored in this folder.
