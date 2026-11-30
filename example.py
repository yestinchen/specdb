"""Check two candidate writes against a request contract."""

import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from specdb.check import check_statement
from specdb.contracts.surface import parse


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        db = str(Path(directory) / "stores.sqlite")
        with closing(sqlite3.connect(db)) as connection:
            connection.execute("CREATE TABLE stores (city TEXT PRIMARY KEY, price INTEGER)")
            connection.executemany("INSERT INTO stores VALUES (?, ?)", [("Boston", 20), ("Chicago", 20)])
            connection.commit()

        # Raise prices by 5 at Boston stores.
        intended = "UPDATE stores SET price = price + 5 WHERE city = 'Boston'"
        contract = parse(intended, "sql", db=db)

        print(check_statement(db, contract, intended))
        print(check_statement(db, contract, "UPDATE stores SET price = price + 5"))
