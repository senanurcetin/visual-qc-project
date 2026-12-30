# SEO, social previews and verified screenshot policy

Public pages have route-specific canonical, title, description, Open Graph/Twitter image and JSON-LD WebPage metadata. The social images below are cropped from actual deployed app screenshots, with source hashes verified against existing 14 October 2026 screenshot manifests. The images are not model-performance evidence.

| Public URL | Social JPEG | Verified source PNG | Source SHA-256 | File size |
| --- | --- | --- | --- | ---: |
| https://visual-qc-project-pearl.vercel.app/ | /line/static/seo/visual-qc-social.jpg | docs/assets/visual-qc-dashboard.png | 67cf79bd92eb70ce2013486bcf973e0ba35843bffb5ed5947d085a6b93032823 | 116586 B |
| https://visual-qc-project-pearl.vercel.app/case-study | /line/static/seo/visual-qc-social.jpg | docs/assets/visual-qc-dashboard.png | 67cf79bd92eb70ce2013486bcf973e0ba35843bffb5ed5947d085a6b93032823 | 116586 B |
| https://visual-qc-project-pearl.vercel.app/rag | /line/static/seo/rag-social.jpg | docs/assets/visual-qc-rag.png | 601335d1b365cf119770990b224d3935ef4eb11044b6d5deb5a0f3ca2af168f6 | 96660 B |

## Interpretation and maintenance

- Fraud Analytics displays historical governed BigQuery reports, not continuously observed transactions.
- Smart Factory and Visual QC operator dashboards are simulations, not actual equipment feeds.
- A model benchmark screenshot must not be interpreted as a deployment or plant-performance result.
- Cropping and JPEG compression are image-delivery changes; no metrics or visual content were invented.
- Robots/sitemap endpoints advertise public page URLs only. Robots policy is not API authorization.
- External search indexing and social card cache refresh times are controlled by third-party crawlers.
- Regenerate preview assets only from provenance-verified screenshots and re-run the local validation script.

## Verification

Run: python scripts/check_seo_assets.py
Then verify public URLs plus /robots.txt and /sitemap.xml after release.
