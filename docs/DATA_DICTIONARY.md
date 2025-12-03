# Data Dictionary

## Metadata Columns

| Column | Type | Description |
|--------|------|-------------|
| UID | Integer | Unique identifier |
| Admin2 | String | County name |
| Province_State | String | State name |
| Country_Region | String | Country (US) |
| Lat | Float | Latitude |
| Long_ | Float | Longitude |
| Population | Integer | County population |

## Date Columns

- **Format**: M/D/YY (e.g., 1/22/20)
- **Values**: Cumulative death counts
- **Important**: CUMULATIVE, not daily
- **Range**: 1/22/20 to 3/9/23 (1,143 columns)

## Calculating Daily Deaths
```
Daily deaths on 3/10/23 = Deaths on 3/10/23 - Deaths on 3/9/23
```

---
