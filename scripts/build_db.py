"""Load raw CSVs into DuckDB and build the golden case set."""

from groundtruth.data.cases import build_cases, save_cases
from groundtruth.data.load import build_db, connect


def main() -> None:
    counts = build_db()
    for table, n in counts.items():
        print(f"{table:10} {n:>8} rows")

    con = connect(read_only=False)
    cases = build_cases(con)
    save_cases(con, cases)
    print("\ncases by split and kind:")
    print(con.sql("SELECT split, kind, count(*) AS n FROM cases GROUP BY ALL ORDER BY ALL"))
    print("multi-component failure cases:",
          con.execute("SELECT count(*) FROM cases WHERE len(label) > 1").fetchone()[0])
    con.close()


if __name__ == "__main__":
    main()
