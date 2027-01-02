# Entity-relationship diagram

Matches `web/app/models.py`.

```mermaid
erDiagram
    USERS ||--o{ CHECKS : "makes"
    CHECKS ||--o| RATINGS : "is rated by"
    USERS |o--o{ SUBMISSIONS : "submits"
    USERS |o--o{ SUBMISSIONS : "reviews (expert)"

    USERS {
        int id PK
        string google_id UK "empty until first sign-in"
        string email UK
        string name
        string role "user, expert or admin"
        boolean is_suspended
        datetime created_at
    }

    CHECKS {
        int id PK
        int user_id FK
        string label "crop and disease"
        float confidence
        string status "ok, low_confidence, other, recognition_only"
        datetime created_at
    }

    RATINGS {
        int id PK
        int check_id FK, UK "one rating per check"
        int stars "1 to 5"
        text review
        datetime created_at
    }

    SUBMISSIONS {
        int id PK
        int user_id FK "NULL once approved"
        string image_path
        string suggested_label
        string final_label "set by expert"
        string status "pending, approved or rejected"
        datetime consent_at "proof of consent"
        int reviewed_by FK "expert user"
        datetime reviewed_at
        datetime created_at
    }
```
