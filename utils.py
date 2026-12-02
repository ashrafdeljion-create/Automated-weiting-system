"""Stats SA benchmark and common survey data utilities."""

import json
import re
from datetime import date
from io import BytesIO
from numbers import Real
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import pandas as pd
import pyreadstat
from pypdf import PdfReader


PROVINCES = [
    "Eastern Cape",
    "Free State",
    "Gauteng",
    "KwaZulu-Natal",
    "Limpopo",
    "Mpumalanga",
    "Northern Cape",
    "North West",
    "Western Cape",
]

POPULATION_GROUPS = [
    "Black African",
    "Coloured",
    "Indian/Asian",
    "White",
    "RSA",
]

DIMENSIONS = {
    "Age group": "age_group",
    "Sex": "sex",
    "Race / population group": "population_group",
    "Province": "province",
}

_AGE_ROW = re.compile(
    r"^\s*(\d{1,2})\s*(?:[-–—\ufffd]\s*(\d{1,2})|(\+))\s+(.*)$"
)

STATS_SA_ARCHIVE_YEAR = 2026
STATS_SA_ARCHIVE_URL = (
    "https://www.statssa.gov.za/publications/P0302/P03022026.pdf"
)


def fetch_latest_stats_sa_population(current_year=None, timeout=30):
    year = current_year or date.today().year
    errors = []

    for candidate_year in range(year, max(year - 5, 2019), -1):
        url = (
            "https://www.statssa.gov.za/publications/P0302/"
            f"P0302{candidate_year}.pdf"
        )
        try:
            request = Request(
                url,
                headers={
                    "User-Agent": (
                        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                        "AppleWebKit/537.36 (KHTML, like Gecko) "
                        "Chrome/131.0.0.0 Safari/537.36"
                    ),
                    "Referer": "https://www.statssa.gov.za/",
                },
            )
            with urlopen(request, timeout=timeout) as response:
                pdf_bytes = response.read()
        except HTTPError as exc:
            if exc.code == 404:
                continue
            errors.append(f"{candidate_year}: HTTP {exc.code}")
            break
        except URLError as exc:
            errors.append(f"{candidate_year}: {exc.reason}")
            break

        if not pdf_bytes.startswith(b"%PDF"):
            errors.append(f"{candidate_year}: publication is not a PDF")
            continue

        try:
            table = parse_stats_sa_population_pdf(pdf_bytes, candidate_year)
        except Exception as exc:
            errors.append(f"{candidate_year}: could not read PDF ({exc})")
            continue
        return table, candidate_year, url, pdf_bytes

    detail = "; ".join(errors) if errors else "no recent publication was found"
    raise RuntimeError(f"Could not retrieve Stats SA population estimates: {detail}")


def load_stats_sa_population(current_year=None, timeout=30):
    try:
        population, year, url, pdf_bytes = fetch_latest_stats_sa_population(
            current_year=current_year, timeout=timeout
        )
        return population, year, url, False, pdf_bytes
    except RuntimeError as live_error:
        archive_path = (
            Path(__file__).parent
            / "data"
            / f"stats_sa_population_{STATS_SA_ARCHIVE_YEAR}.csv"
        )
        if not archive_path.is_file():
            raise RuntimeError(
                f"{live_error}; the archived Stats SA benchmark file is missing"
            ) from live_error
        archive_pdf_path = archive_path.with_suffix(".pdf")

        try:
            population = pd.read_csv(archive_path)
        except (OSError, ValueError, pd.errors.ParserError) as exc:
            raise RuntimeError(
                f"Could not read the archived Stats SA benchmark file: {exc}"
            ) from exc
        try:
            pdf_bytes = archive_pdf_path.read_bytes()
        except OSError as exc:
            raise RuntimeError(
                f"Could not read the archived Stats SA report: {exc}"
            ) from exc
        if not pdf_bytes.startswith(b"%PDF"):
            raise ValueError("The archived Stats SA report is not a valid PDF.")

        required_columns = {
            "year",
            "geography",
            "population_group",
            "age_group",
            "sex",
            "population",
        }
        if not required_columns.issubset(population.columns):
            raise ValueError(
                "The archived Stats SA benchmark file has an invalid schema."
            )
        if set(population["year"].dropna().unique()) != {
            STATS_SA_ARCHIVE_YEAR
        }:
            raise ValueError(
                "The archived Stats SA benchmark file has an unexpected year."
            )
        if population.duplicated(
            ["geography", "population_group", "age_group", "sex"]
        ).any():
            raise ValueError(
                "The archived Stats SA benchmark file contains duplicate rows."
            )

        return (
            population,
            STATS_SA_ARCHIVE_YEAR,
            STATS_SA_ARCHIVE_URL,
            True,
            pdf_bytes,
        )


def parse_stats_sa_population_pdf(pdf_bytes, year):
    reader = PdfReader(BytesIO(pdf_bytes))
    texts = [page.extract_text() or "" for page in reader.pages]

    national_page = next(
        (
            index
            for index, text in enumerate(texts)
            if "Table 5" in text
            and "by population group, age and sex" in text
            and "Black African" in text
        ),
        None,
    )
    if national_page is None:
        raise ValueError("the national age, sex and population-group table is missing")
    national_text = reader.pages[national_page].extract_text(
        extraction_mode="layout"
    )

    records = []
    for line in national_text.splitlines():
        match = _AGE_ROW.match(line.replace("\u00a0", " "))
        if not match:
            continue
        age_group, numbers = _age_group_and_numbers(match)
        if len(numbers) != 15:
            continue
        for group_index, population_group in enumerate(POPULATION_GROUPS):
            start = group_index * 3
            for sex, count in zip(
                ("Male", "Female"), (numbers[start], numbers[start + 1])
            ):
                records.append(
                    {
                        "year": year,
                        "geography": "South Africa",
                        "population_group": population_group,
                        "age_group": age_group,
                        "sex": sex,
                        "population": count,
                    }
                )
    if len(records) != 17 * len(POPULATION_GROUPS) * 2:
        raise ValueError(
            "unexpected number of age rows in the national table "
            f"({len(records)} category records)"
        )

    province_pages = [
        (index, text)
        for index, text in enumerate(texts)
        if ("Table 10 (a)" in text or "Table 10 (b)" in text)
        and "by age and sex" in text
    ]
    for page_index, _ in province_pages:
        text = reader.pages[page_index].extract_text(extraction_mode="layout")
        if "Table 10 (a)" in text:
            page_provinces = PROVINCES[:4]
        elif "Table 10 (b)" in text:
            page_provinces = PROVINCES[4:]
        else:
            continue

        for line in text.splitlines():
            match = _AGE_ROW.match(line.replace("\u00a0", " "))
            if not match:
                continue
            age_group, numbers = _age_group_and_numbers(match)
            if len(numbers) != len(page_provinces) * 3:
                continue
            for province_index, province in enumerate(page_provinces):
                start = province_index * 3
                for sex, count in zip(
                    ("Male", "Female"), (numbers[start], numbers[start + 1])
                ):
                    records.append(
                        {
                            "year": year,
                            "geography": province,
                            "population_group": "All population groups",
                            "age_group": age_group,
                            "sex": sex,
                            "population": count,
                        }
                    )

    province_rows = sum(
        row["geography"] != "South Africa" for row in records
    )
    if province_rows != 17 * len(PROVINCES) * 2:
        raise ValueError(
            "unexpected number of age rows in the provincial tables "
            f"({province_rows} category records)"
        )
    return pd.DataFrame.from_records(records)


def _age_group_and_numbers(match):
    start, end, plus, values = match.groups()
    age_group = f"{start}+" if plus else f"{start}-{end}"
    cells = re.split(r"\s{2,}", values.strip())
    numbers = [
        int(re.sub(r"[,\s]", "", value))
        for value in cells
        if re.search(r"\d", value)
    ]
    return age_group, numbers


def stats_sa_targets(population, geography, dimensions):
    if not dimensions:
        raise ValueError("Select at least one benchmark dimension.")

    if "province" in dimensions:
        if geography != "South Africa":
            raise ValueError(
                "Select South Africa as the geography when weighting province."
            )
        if "population_group" in dimensions:
            raise ValueError(
                "The Stats SA provincial table does not provide population-group "
                "targets."
            )
        rows = population.loc[
            (population["geography"] != "South Africa")
            & (population["population_group"] == "All population groups")
        ].copy()
        rows["province"] = rows["geography"]
    elif geography == "South Africa":
        rows = population.loc[population["geography"] == "South Africa"].copy()
        if "population_group" in dimensions:
            rows = rows.loc[rows["population_group"] != "RSA"]
        else:
            rows = rows.loc[rows["population_group"] == "RSA"]
    else:
        if "population_group" in dimensions:
            raise ValueError(
                "The selected Stats SA provincial table does not provide "
                "population-group targets."
            )
        rows = population.loc[population["geography"] == geography].copy()

    target = (
        rows.groupby(dimensions, observed=True, as_index=False)["population"]
        .sum()
    )
    if target.empty or target["population"].sum() <= 0:
        raise ValueError("Stats SA returned no population for this selection.")
    target["target_percent"] = (
        target["population"] / target["population"].sum() * 100
    )
    return target


def load_benchmark_source(file_name, file_bytes):
    """Load one metadata-bearing benchmark file into normalized marginal targets."""
    suffix = Path(file_name).suffix.lower()
    if suffix == ".json":
        payload = json.loads(file_bytes.decode("utf-8-sig"))
        if not isinstance(payload, dict):
            raise ValueError("A JSON benchmark must contain a metadata object.")
        metadata = payload.get("metadata", payload)
        marginal_targets = payload.get("marginal_targets")
    elif suffix == ".csv":
        table = pd.read_csv(BytesIO(file_bytes), dtype=str)
        table.columns = [str(column).strip().lower() for column in table.columns]
        metadata = _benchmark_csv_metadata(table)
        marginal_targets = table
    elif suffix in {".xls", ".xlsx"}:
        workbook = pd.ExcelFile(BytesIO(file_bytes))
        sheets = {sheet.strip().lower(): sheet for sheet in workbook.sheet_names}
        if "metadata" not in sheets or "marginal_targets" not in sheets:
            raise ValueError(
                "Excel benchmarks need 'Metadata' and 'marginal_targets' tabs."
            )
        metadata = _benchmark_excel_metadata(
            pd.read_excel(workbook, sheet_name=sheets["metadata"])
        )
        marginal_targets = pd.read_excel(
            workbook, sheet_name=sheets["marginal_targets"]
        )
    else:
        raise ValueError("Benchmark sources must be JSON, CSV, XLS, or XLSX files.")

    required_metadata = {
        "source_name",
        "release_year",
        "universe_definition",
    }
    if not isinstance(metadata, dict) or not required_metadata.issubset(metadata):
        raise ValueError(
            "Benchmark metadata must include source_name, release_year, "
            "and universe_definition."
        )
    if pd.isna(metadata["source_name"]) or pd.isna(
        metadata["universe_definition"]
    ):
        raise ValueError("Benchmark source_name and universe_definition cannot be blank.")
    source_name = str(metadata["source_name"]).strip()
    universe = str(metadata["universe_definition"]).strip()
    try:
        release_year_value = float(metadata["release_year"])
    except (TypeError, ValueError) as exc:
        raise ValueError("Benchmark release_year must be a whole year.") from exc
    if not release_year_value.is_integer():
        raise ValueError("Benchmark release_year must be a whole year.")
    release_year = int(release_year_value)
    if not source_name or not universe:
        raise ValueError("Benchmark source_name and universe_definition cannot be blank.")

    rows = _benchmark_target_rows(marginal_targets)
    if rows.empty or not {"variable", "category", "target_percent"}.issubset(
        rows.columns
    ):
        raise ValueError(
            "marginal_targets must contain variable, category, and target_percent."
        )

    normalized_rows = []
    for row in rows.to_dict("records"):
        if pd.isna(row["variable"]) or pd.isna(row["category"]):
            raise ValueError("Benchmark variable and category names cannot be blank.")
        variable = category_label(row["variable"]).strip()
        category = normalize_benchmark_category(variable, row["category"])
        if not variable or not category:
            raise ValueError("Benchmark variable and category names cannot be blank.")
        try:
            target_percent = float(row["target_percent"])
        except (TypeError, ValueError) as exc:
            raise ValueError("Benchmark target_percent values must be numeric.") from exc
        if not pd.notna(target_percent) or target_percent < 0:
            raise ValueError("Benchmark target_percent values must be non-negative.")
        normalized_rows.append(
            {
                "variable": variable,
                "category": category,
                "target_percent": target_percent,
            }
        )

    table = pd.DataFrame(normalized_rows)
    grouped = table.groupby(
        ["variable", "category"], observed=True, as_index=False
    )["target_percent"].sum()
    targets = {}
    for variable, variable_rows in grouped.groupby("variable", sort=False):
        values = dict(
            zip(
                variable_rows["category"],
                variable_rows["target_percent"].astype(float),
            )
        )
        total = sum(values.values())
        if abs(total - 1.0) <= 1e-6:
            values = {category: value * 100 for category, value in values.items()}
        elif abs(total - 100.0) > 1e-6:
            raise ValueError(
                f"Targets for '{variable}' must sum to 1.0 or 100.0 "
                f"(currently {total:.8g})."
            )
        targets[variable] = values

    return {
        "source_name": source_name,
        "release_year": release_year,
        "universe_definition": universe,
        "marginal_targets": targets,
    }


def _benchmark_csv_metadata(table):
    required = {"source_name", "release_year", "universe_definition"}
    if not required.issubset(table.columns):
        raise ValueError(
            "Benchmark CSV columns must include source_name, release_year, "
            "universe_definition, variable, category, and target_percent."
        )
    metadata = {}
    for key in required:
        values = table[key].dropna().astype(str).str.strip().unique()
        if len(values) != 1:
            raise ValueError(f"Benchmark CSV must have exactly one {key} value.")
        metadata[key] = values[0]
    return metadata


def _benchmark_excel_metadata(table):
    table.columns = [str(column).strip().lower() for column in table.columns]
    if {"key", "value"}.issubset(table.columns):
        return {
            str(key).strip().lower(): value
            for key, value in zip(table["key"], table["value"])
        }
    if len(table) == 1:
        return {
            str(key).strip().lower(): value for key, value in table.iloc[0].items()
        }
    raise ValueError(
        "The Metadata tab must contain key/value columns or one row of metadata."
    )


def _benchmark_target_rows(marginal_targets):
    if isinstance(marginal_targets, dict):
        records = []
        for variable, categories in marginal_targets.items():
            if not isinstance(categories, dict):
                raise ValueError(
                    "JSON marginal_targets must map variables to category percentages."
                )
            records.extend(
                {
                    "variable": variable,
                    "category": category,
                    "target_percent": percent,
                }
                for category, percent in categories.items()
            )
        rows = pd.DataFrame.from_records(records)
    elif isinstance(marginal_targets, list):
        rows = pd.DataFrame.from_records(marginal_targets)
    elif isinstance(marginal_targets, pd.DataFrame):
        rows = marginal_targets.copy()
    else:
        raise ValueError("marginal_targets must be a table or variable mapping.")
    rows.columns = [str(column).strip().lower() for column in rows.columns]
    return rows


def normalize_benchmark_category(variable, value):
    label = category_label(value).strip()
    normalized_variable = normalized_label(variable)
    normalized_value = normalized_label(label)
    if normalized_variable in {"province", "region"}:
        aliases = {
            "kzn": "KwaZulu-Natal",
            "kwazulunatal": "KwaZulu-Natal",
            "ec": "Eastern Cape",
            "fs": "Free State",
            "gp": "Gauteng",
            "lp": "Limpopo",
            "mp": "Mpumalanga",
            "nc": "Northern Cape",
            "nw": "North West",
            "wc": "Western Cape",
        }
        return aliases.get(normalized_value, label)
    if normalized_variable in {
        "populationgroup",
        "race",
        "racepopulationgroup",
        "ethnicity",
    }:
        aliases = {
            "black": "Black African",
            "african": "Black African",
            "blackafrican": "Black African",
            "indian": "Indian/Asian",
            "asian": "Indian/Asian",
            "indianasian": "Indian/Asian",
        }
        return aliases.get(normalized_value, label)
    return label


def age_floor_from_universe(universe_definition):
    normalized = normalized_label(universe_definition)
    if normalized in {"totalpopulation", "allages", "populationallages"}:
        return 0
    match = re.search(r"(\d{1,3})\s*\+", str(universe_definition))
    if match:
        return int(match.group(1))
    raise ValueError(
        f"Cannot determine the age floor from universe '{universe_definition}'."
    )


def filter_age_targets_to_universe(
    distribution, benchmark_universe, sample_universe
):
    """Filter whole age bands to the survey floor and re-normalize to 100%."""
    retained_categories = age_categories_for_universe(
        distribution, benchmark_universe, sample_universe
    )
    retained = {
        category: float(target_percent)
        for category, target_percent in distribution.items()
        if category in retained_categories
    }
    total = sum(retained.values())
    if total <= 0:
        raise ValueError("No age benchmark categories remain for the survey universe.")
    return {
        category: target_percent / total * 100
        for category, target_percent in retained.items()
    }


def age_categories_for_universe(categories, benchmark_universe, sample_universe):
    benchmark_floor = age_floor_from_universe(benchmark_universe)
    sample_floor = age_floor_from_universe(sample_universe)
    if benchmark_floor == sample_floor:
        return set(categories)
    if benchmark_floor > sample_floor:
        raise ValueError(
            "The age benchmark excludes ages included in the survey universe; "
            "a broader benchmark is required."
        )

    retained = set()
    for category in categories:
        match = re.fullmatch(
            r"\s*(\d{1,3})\s*(?:[-–—]\s*(\d{1,3})|(\+))\s*",
            str(category),
        )
        if not match:
            raise ValueError(
                f"Cannot filter age category '{category}' to the "
                f"{sample_universe} universe."
            )
        lower = int(match.group(1))
        upper = None if match.group(3) else int(match.group(2))
        if upper is not None and upper < sample_floor:
            continue
        if lower < sample_floor and (upper is None or upper >= sample_floor):
            raise ValueError(
                f"Age category '{category}' crosses the {sample_floor}+ survey "
                "floor; use finer benchmark age bands to filter it accurately."
            )
        retained.add(category)
    if not retained:
        raise ValueError("No age benchmark categories remain for the survey universe.")
    return retained


def validate_sample_age_universe(series, sample_universe, value_labels=None):
    """Reject observed ages or grouped categories below/crossing the declared floor."""
    sample_floor = age_floor_from_universe(sample_universe)
    if sample_floor == 0:
        return
    labels = value_labels or {}
    values = series.dropna().unique().tolist()
    if pd.api.types.is_numeric_dtype(series) and not labels:
        numeric_values = pd.to_numeric(series.dropna(), errors="coerce")
        looks_like_ages = (
            not numeric_values.empty
            and numeric_values.max() > 15
            and numeric_values.max() <= 120
        )
        if looks_like_ages and (
            numeric_values.isna().any()
            or (numeric_values < sample_floor).any()
        ):
            raise ValueError(
                f"The survey data contains ages below the declared "
                f"{sample_floor}+ universe."
            )
        if looks_like_ages:
            return

    for value in values:
        label = labels.get(value, value)
        match = re.fullmatch(
            r"\s*(\d{1,3})\s*(?:[-–—]\s*(\d{1,3})|(\+))\s*",
            str(label),
        )
        if not match:
            continue
        lower = int(match.group(1))
        upper = None if match.group(3) else int(match.group(2))
        if upper is not None and upper < sample_floor:
            raise ValueError(
                f"The survey data contains age category '{label}' below the "
                f"declared {sample_floor}+ universe."
            )
        if lower < sample_floor and (upper is None or upper >= sample_floor):
            raise ValueError(
                f"Survey age category '{label}' crosses the declared "
                f"{sample_floor}+ universe boundary."
            )


def validate_marginal_targets(targets, tolerance=1e-6):
    for variable, distribution in targets.items():
        values = [float(value) for value in distribution.values()]
        total = sum(values)
        if not values or any(not pd.notna(value) or value < 0 for value in values):
            raise ValueError(f"Active target rim '{variable}' is invalid.")
        if not (
            abs(total - 1.0) <= tolerance
            or abs(total - 100.0) <= tolerance
        ):
            raise ValueError(
                f"Active target rim '{variable}' must sum to 1.0 or 100.0 "
                f"within {tolerance:g} (currently {total:.8g})."
            )


def age_value_to_group(value):
    try:
        age = float(value)
    except (TypeError, ValueError):
        return None
    if not age.is_integer() or age < 0 or age > 120:
        return None
    age = int(age)
    if age >= 80:
        return "80+"
    start = (age // 5) * 5
    return f"{start}-{start + 4}"


def age_value_to_category(value, categories):
    try:
        age = float(value)
    except (TypeError, ValueError):
        return None
    if not age.is_integer() or age < 0 or age > 120:
        return None
    age = int(age)
    matches = []
    for category in categories:
        match = re.fullmatch(
            r"\s*(\d{1,3})\s*(?:[-–—]\s*(\d{1,3})|(\+))\s*",
            str(category),
        )
        if not match:
            return None
        lower = int(match.group(1))
        upper = None if match.group(3) else int(match.group(2))
        if age >= lower and (upper is None or age <= upper):
            matches.append(category)
    return matches[0] if len(matches) == 1 else None


def category_label(value):
    if pd.isna(value):
        return "(Missing)"
    if isinstance(value, Real) and not isinstance(value, bool):
        if float(value).is_integer():
            return str(int(value))
    if isinstance(value, str) and "." in value:
        try:
            numeric_value = float(value)
        except ValueError:
            return value
        if numeric_value.is_integer():
            return str(int(numeric_value))
    return str(value)


def category_display_label(variable, value, variable_value_labels):
    code = category_label(value)
    labels = variable_value_labels.get(variable, {})
    value_label = labels.get(value)
    if value_label is None:
        value_label = next(
            (
                label
                for category, label in labels.items()
                if category_label(category) == code
            ),
            None,
        )
    if value_label is None:
        return code
    label = category_label(value_label)
    return code if label == code else f"{code}. {label}"


def labeled_category_label(variable, value, variable_value_labels):
    labels = variable_value_labels.get(variable, {})
    value_label = labels.get(value)
    if value_label is None:
        value_label = next(
            (
                label
                for code, label in labels.items()
                if category_label(code) == category_label(value)
            ),
            None,
        )
    if value_label is None:
        return category_label(value)

    label = category_label(value_label)
    code = category_label(value)
    if normalized_label(label) == normalized_label(code):
        return label
    return f"{label} ({code})"


def normalized_label(value):
    return "".join(
        character for character in category_label(value).lower() if character.isalnum()
    )


def suggested_benchmark_category(dimension, value, categories):
    normalized = normalized_label(value)
    for category in categories:
        if normalized_label(category) == normalized:
            return category

    aliases = {
        "sex": {
            "m": "Male",
            "man": "Male",
            "men": "Male",
            "f": "Female",
            "woman": "Female",
            "women": "Female",
        },
        "population_group": {
            "african": "Black African",
            "black": "Black African",
            "indian": "Indian/Asian",
            "asian": "Indian/Asian",
        },
    }
    suggestion = aliases.get(dimension, {}).get(normalized)
    return suggestion if suggestion in categories else None


def suggested_dataset_column(columns, dimension, variable_labels):
    indicators = {
        "age_group": ("age", "agegroup", "ageband"),
        "sex": ("sex", "gender"),
        "population_group": ("populationgroup", "race", "ethnicity"),
        "province": ("province", "region"),
    }
    matches = []
    for column in columns:
        searchable = normalized_label(
            f"{column} {variable_labels.get(column, '')}"
        )
        score = max(
            (
                3 if searchable == indicator
                else 2 if searchable.startswith(indicator)
                else 1 if indicator in searchable
                else 0
                for indicator in indicators[dimension]
            ),
            default=0,
        )
        if score:
            matches.append((score, column))
    if not matches:
        return None
    best_score = max(score for score, _ in matches)
    best_matches = [column for score, column in matches if score == best_score]
    return best_matches[0] if len(best_matches) == 1 else None


def make_sample_columns(data, variables, prefix):
    working = pd.DataFrame(index=data.index)
    mapping = {}
    for index, variable in enumerate(variables):
        output_column = f"__{prefix}_{index}"
        working[output_column] = data[variable].map(category_label)
        mapping[variable] = output_column
    return working, mapping


def read_sav_bytes(file_bytes):
    return pyreadstat.read_sav(BytesIO(file_bytes), user_missing=True)


def missing_value_mask(data, variable, missing_ranges):
    series = data[variable]
    mask = series.isna()
    for definition in missing_ranges.get(variable, []):
        low = definition["lo"]
        high = definition["hi"]
        if low == high:
            mask |= series.eq(low)
        else:
            mask |= series.between(low, high)
    return mask


def prepare_analysis_data(data, metadata):
    analysis_data = data.copy()
    missing_masks = {}
    missing_ranges = metadata.missing_ranges or {}
    for variable in data.columns:
        mask = missing_value_mask(data, variable, missing_ranges)
        missing_masks[variable] = mask
        if mask.any():
            missing_value = (
                float("nan")
                if pd.api.types.is_numeric_dtype(analysis_data[variable])
                else pd.NA
            )
            analysis_data.loc[mask, variable] = missing_value
    return analysis_data, missing_masks


def weighted_sav_bytes(data, metadata, weight_column):
    output = data.copy()
    labels = dict(metadata.column_names_to_labels or {})
    labels[weight_column] = "Final survey weight"
    columns = set(output.columns)
    value_labels = {
        name: labels_for_values
        for name, labels_for_values in (metadata.variable_value_labels or {}).items()
        if name in columns
    }
    missing_ranges = {
        name: ranges
        for name, ranges in (metadata.missing_ranges or {}).items()
        if name in columns
    }
    display_widths = {
        name: width
        for name, width in (metadata.variable_display_width or {}).items()
        if name in columns
    }
    measures = {
        name: measure
        for name, measure in (metadata.variable_measure or {}).items()
        if name in columns
    }
    formats = {
        name: variable_format
        for name, variable_format in (
            metadata.original_variable_types or {}
        ).items()
        if name in columns
    }

    with TemporaryDirectory() as temp_dir:
        output_path = Path(temp_dir) / "weighted_data.sav"
        pyreadstat.write_sav(
            output,
            str(output_path),
            file_label=metadata.file_label or "",
            column_labels={name: labels.get(name) for name in output.columns},
            variable_value_labels=value_labels,
            missing_ranges=missing_ranges,
            variable_display_width=display_widths,
            variable_measure=measures,
            variable_format=formats,
            note=metadata.notes,
            compress=True,
        )
        return output_path.read_bytes()


def excel_report_bytes(diagnostics, comparison, settings, provenance=None):
    summary = pd.DataFrame([{**settings, **diagnostics}])
    output = BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        summary.to_excel(writer, sheet_name="Diagnostics", index=False)
        comparison.to_excel(writer, sheet_name="Target comparison", index=False)
        if provenance is not None:
            provenance.to_excel(writer, sheet_name="Benchmark provenance", index=False)
    return output.getvalue()
