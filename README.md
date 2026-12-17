# Business Sales Performance Analysis

Analysis of four years of retail transactions (Sample Superstore, 2014–2017) to find what drives **revenue and profit**, and what the business should change.

**Headline finding:** revenue grew 51% from 2014 to 2017, but heavy discounting wipes out profit. Order lines discounted above 20% are 14% of the data and lose about $135k combined, almost half of total profit ($286k).

![Average profit by discount level](figures/discount_profit.png)

## Key findings

| Area | Finding |
| --- | --- |
| Overall | $2.30M revenue, $286k profit, 12.5% margin |
| Growth | Revenue up from $484k (2014) to $733k (2017), +51% |
| Seasonality | September, November and December bring in about 43% of yearly revenue |
| Products | Revenue is spread widely: the top 10 of 1,850 products make up only 10.6% |
| Categories | Technology leads revenue ($836k, 17.4% margin); Furniture earns almost as much revenue ($742k) at only a 2.5% margin |
| Sub-categories | Tables (−$17.7k), Bookcases (−$3.5k) and Supplies (−$1.2k) lose money overall |
| Regions | West leads revenue and margin (14.9%); Central has the lowest margin (7.9%) and the highest average discount (24%) |
| Discounts | Order lines with no discount earn $67 on average; every band above 20% loses money on average |

## Recommendations

1. **Cap discounts at 20%**, the single biggest profit lever.
2. **Fix Furniture pricing**, starting with Tables and Bookcases.
3. **Review the Central region's discount policy.**
4. **Plan stock and marketing for the September–December peak.**
5. **Grow high-margin lines** such as Copiers, Accessories, Paper and Labels without heavy discounts.

## Charts

| Revenue trend | Seasonality |
| --- | --- |
| ![Monthly revenue](figures/monthly_sales.png) | ![Seasonality](figures/seasonality.png) |
| **Category revenue and margin** | **Profit by sub-category** |
| ![Category](figures/category_sales.png) | ![Sub-category profit](figures/subcategory_profit.png) |
| **Region revenue and margin** | **Top 10 products** |
| ![Region](figures/region_sales.png) | ![Top products](figures/top_products.png) |

## Method

1. **Data cleaning:** checked for missing values and duplicates (none found) and converted order and ship dates to datetime. Loss-making rows are real losses and were kept.
2. **Analysis:** yearly growth and margin, monthly trend and seasonality, product concentration, category and sub-category revenue vs profit, regional margin and discount levels, and average profit by discount band.
3. **Recommendations** follow directly from the findings above.

## Repository structure

```
FUTURE_DS_01/
├── TASK1.ipynb                    # full analysis (runs top to bottom)
├── data/Sample - Superstore.csv   # dataset (9,994 order lines)
├── figures/                       # charts saved by the notebook
├── requirements.txt
└── README.md
```

## How to run

```bash
pip install -r requirements.txt
jupyter notebook TASK1.ipynb
```

Run all cells from the repository folder; charts are saved to `figures/`.

## Limitations

- Sample Superstore is a public training dataset, so the findings show the method rather than describing a real company.
- Costs behind the recorded profit are not available.
- The analysis is descriptive: it shows associations, such as between discounts and losses, not proven causes.

## Tools

Python, Pandas, Matplotlib, Seaborn, Jupyter Notebook

## Author

**Monwabisi Thebe** · Data Science & Analytics Intern, Future Interns (April–May 2026)
[GitHub](https://github.com/MonwabisiThebe) · [LinkedIn](https://www.linkedin.com/in/monwabisi-thebe)
