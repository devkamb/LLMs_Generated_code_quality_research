# Database Setup

This guide explains the MySQL database setup for the Code Translation API.

## Database Architecture

- **Cloud SQL MySQL 8.0**: Managed database service on GCP
- **SQLAlchemy ORM**: Object-Relational Mapping for Python
- **Terraform**: Infrastructure-as-code for deployment

## Configuration

Configure the database using environment variables:

```
DB_HOST=<database-host>
DB_USER=root
DB_PASSWORD=<password>
DB_NAME=code_translator
```

You can also set a complete database URL:

```
DATABASE_URL=mysql+pymysql://root:password@host:3306/code_translator
```

## Cloud SQL Connection

To connect to Google Cloud SQL:

1. Get the database IP from terraform:

   ```bash
   cd terraform
   terraform output -raw database_ip
   ```

2. Update environment variables:
   ```
   DB_HOST=<db-ip-address>
   DB_USER=root
   DB_PASSWORD=<your-password>
   ```

## Checking Connection

Use the API endpoint:

```
GET /db-status
```

Response:

```json
{
  "status": "connected",
  "database": "mysql",
  "host": "35.123.456.789",
  "version": "8.0.35-google"
}
```

## Testing Connection

```python
from sqlalchemy import create_engine, text
engine = create_engine("mysql+pymysql://root:pass@host/database")
with engine.connect() as conn:
    conn.execute(text("SELECT 1"))
```
