"""Private, standard-library-only worker for isolated disk queries."""
import pickle
import sqlite3
import sys


def main():
    connection = None
    try:
        request = pickle.load(sys.stdin.buffer)
        connection = sqlite3.connect(request["uri"], uri=True)
        cache = request["cache_mib"] * 1024
        connection.execute(f"PRAGMA cache_size=-{cache}")
        connection.execute("PRAGMA temp_store=FILE")
        connection.execute("PRAGMA mmap_size=0")
        # This setting is process-wide. Isolation avoids changing an application's
        # unrelated SQLite connections and encourages the sorter to spill early.
        connection.execute(f"PRAGMA soft_heap_limit={cache * 2048}")
        allowed = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ,
                   sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE}
        connection.set_authorizer(
            lambda action, *args: sqlite3.SQLITE_OK if action in allowed else sqlite3.SQLITE_DENY
        )
        cursor = connection.execute(request["sql"], request["parameters"])
        if cursor.description is None:
            raise ValueError("Expected a query returning rows")
        while True:
            batch = cursor.fetchmany(request["batch_size"])
            if not batch:
                break
            pickle.dump(("batch", batch), sys.stdout.buffer)
            sys.stdout.buffer.flush()
        pickle.dump(("done", None), sys.stdout.buffer)
    except Exception as error:
        pickle.dump(("error", error), sys.stdout.buffer)
    finally:
        if connection is not None:
            connection.close()
        sys.stdout.buffer.flush()


if __name__ == "__main__":
    main()
