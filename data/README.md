# CSV layout

Use UTF-8 with headers. Place files in the subdirectories below. See [input preparation and sources](../DATA.md).

| Directory | Files | Fields |
|---|---|---|
| MPQA-T | train.csv, val.csv, test.csv | input, output |
| MPQA-P | train.csv, val.csv, test.csv | input, output |
| MPQA-I | train.csv, val.csv, test.csv | input, output |
| AGNEWS | train.csv, test.csv | Title, Description, Class Index |
| AMAZON_REVIEWS | train.csv, val.csv, test.csv | review_title, review_body, language, stars |

Class Index is an integer from 1 through 4. English reviews have language en and integer stars from 1 through 5. MPQA inputs and outputs are strings.
