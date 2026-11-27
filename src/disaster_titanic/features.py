"""Feature engineering helpers shared across notebooks.

Each function takes a DataFrame and returns a new DataFrame with
additional/modified columns; none of them mutate the input in place so
they can be chained or reordered safely in a notebook cell.
"""

import pandas as pd

# A passenger group: same surname, class and ticket (see add_group_size and GroupSurvival)
GROUP_COLUMNS = ["Surname", "Pclass", "Ticket"]

TITLE_MAP = {
    "Mlle": "Miss",
    "Ms": "Miss",
    "Mme": "Mrs",
    "Lady": "Rare",
    "the Countess": "Rare",
    "Capt": "Rare",
    "Col": "Rare",
    "Don": "Rare",
    "Dr": "Rare",
    "Major": "Rare",
    "Rev": "Rare",
    "Sir": "Rare",
    "Jonkheer": "Rare",
    "Dona": "Rare",
}


def add_title(df: pd.DataFrame) -> pd.DataFrame:
    """Extract an honorific title from `Name` and normalize rare ones."""
    df = df.copy()
    df["Title"] = df["Name"].str.extract(r",\s*([^.]+)\.")[0].str.strip()
    df["Title"] = df["Title"].replace(TITLE_MAP)
    return df


def add_name_parts(df: pd.DataFrame) -> pd.DataFrame:
    """Split `Name` ("Surname, Title. Given names (Alt name) "Nickname"") into columns.

    Adds `Surname`, `Title` (normalized, see `add_title`), `GivenNames`,
    `AltName` (text in parentheses, e.g. a wife's maiden name) and `Nickname`
    (text in double quotes). Missing parts are NaN.
    """
    df = add_title(df)
    name = df["Name"]
    # Remove the quotes of aliases like ("Pentcho") so they stay in AltName only
    alt = name.str.extract(r"\(([^)]*)\)")[0].str.replace('"', "", regex=False)
    after_title = name.str.split("(", n=1).str[0].str.replace(r"^[^,]*,\s*[^.]+\.\s*", "", regex=True)
    nickname = after_title.str.extract(r'"([^"]*)"')[0]
    # Some names have stray quotes next to the parentheses, so drop every quote
    given = after_title.str.replace(r'"[^"]*"', "", regex=True).str.replace('"', "", regex=False)
    given = given.str.replace(r"\s+", " ", regex=True).str.strip()

    df["Surname"] = name.str.split(",").str[0].str.strip()
    df["GivenNames"] = given.replace("", pd.NA)
    df["AltName"] = alt.str.strip()
    df["Nickname"] = nickname
    return df


def add_family_size(df: pd.DataFrame) -> pd.DataFrame:
    """Combine `SibSp` and `Parch` into family size and an `IsAlone` flag."""
    df = df.copy()
    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
    df["IsAlone"] = (df["FamilySize"] == 1).astype(int)
    return df


def add_group_size(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Add `GroupSize`: number of passengers sharing `GROUP_COLUMNS`, counted on train + test.

    Counting over both sets gives the real size of each group. It does not use
    `Survived`, so computing it before the CV split causes no target leakage.
    Requires `Surname` (see `add_name_parts`). Returns new (train, test) DataFrames.
    """
    full = pd.concat([train, test], ignore_index=True)
    size = full.groupby(GROUP_COLUMNS)["PassengerId"].transform("count")
    train, test = train.copy(), test.copy()
    train["GroupSize"] = size.iloc[: len(train)].to_numpy()
    test["GroupSize"] = size.iloc[len(train) :].to_numpy()
    return train, test


def ticket_group(full: pd.DataFrame, max_gap: int = 1, max_size: int = 11) -> pd.Series:
    """Group passengers whose tickets are identical or consecutive.

    Tickets are split into a normalized prefix (upper case, without dots, slashes or
    spaces) and a number. Within the same prefix and `Pclass`, tickets whose numbers
    differ by at most `max_gap` are chained into one group (100, 101, 102 -> one group),
    which links relatives or friends with different surnames who bought tickets together.
    Chaining can merge long runs of unrelated tickets sold in a row, so a group larger
    than `max_size` (the largest family aboard has 11 people) falls back to the ticket alone.
    Tickets without a number (e.g. "LINE") keep their own ticket as group.
    """
    ticket = full["Ticket"]
    number = pd.to_numeric(ticket.str.extract(r"(\d+)$")[0], errors="coerce")
    prefix = ticket.str.replace(r"\d+$", "", regex=True).str.upper().str.replace(r"[.\s/]", "", regex=True)
    parts = pd.DataFrame({"prefix": prefix, "Pclass": full["Pclass"], "number": number})
    numbered = parts.dropna(subset=["number"]).sort_values(["prefix", "Pclass", "number"])
    new_block = (
        (numbered["prefix"] != numbered["prefix"].shift())
        | (numbered["Pclass"] != numbered["Pclass"].shift())
        | (numbered["number"].diff() > max_gap)
    )
    group = pd.Series(ticket.to_numpy(), index=full.index, dtype=object)
    group.loc[numbered.index] = "consec_" + new_block.cumsum().astype(str)
    too_big = group.map(group.value_counts()) > max_size
    return group.where(~too_big, ticket)


def add_ticket_group(train: pd.DataFrame, test: pd.DataFrame, **kwargs) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Add `TicketGroup` (see `ticket_group`) and its size `TicketGroupSize`, computed on train + test.

    Does not use `Survived`, so it is safe before the CV split. Returns new (train, test) DataFrames.
    """
    full = pd.concat([train, test], ignore_index=True)
    group = ticket_group(full, **kwargs)
    size = group.map(group.value_counts())
    train, test = train.copy(), test.copy()
    train["TicketGroup"] = group.iloc[: len(train)].to_numpy()
    test["TicketGroup"] = group.iloc[len(train) :].to_numpy()
    train["TicketGroupSize"] = size.iloc[: len(train)].to_numpy()
    test["TicketGroupSize"] = size.iloc[len(train) :].to_numpy()
    return train, test


def add_fare_per_person(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Add `TicketCount` and `FarePerPerson` = `Fare` / `TicketCount`, counted on train + test.

    `Fare` is the price of the whole ticket, shared by every passenger travelling on it,
    so dividing by the number of passengers on that ticket gives a per-person price.
    Does not use `Survived`, so it is safe before the CV split. Returns new (train, test) DataFrames.
    """
    full = pd.concat([train, test], ignore_index=True)
    count = full.groupby("Ticket")["PassengerId"].transform("count")
    train, test = train.copy(), test.copy()
    train["TicketCount"] = count.iloc[: len(train)].to_numpy()
    test["TicketCount"] = count.iloc[len(train) :].to_numpy()
    for df in (train, test):
        df["FarePerPerson"] = df["Fare"] / df["TicketCount"]
    return train, test
