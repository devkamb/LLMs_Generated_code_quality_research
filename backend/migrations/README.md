# Database Migrations with Alembic - Team Guide

This guide explains how to use Alembic for database migrations in our Code Translation API backend.

## What is Alembic?

Alembic is a database migration tool for SQLAlchemy. It helps us:

- **Track database schema changes** over time
- **Apply changes safely** to different environments (dev, staging, prod)
- **Rollback changes** if something goes wrong
- **Keep everyone's database in sync**

Think of it like Git for your database schema!

## Quick Start

### 1. Check Current Migration Status

```bash
cd backend
alembic current
```

This shows which migration your database is currently on.

### 2. Apply All Pending Migrations

```bash
cd backend
alembic upgrade head
```

This updates your database to the latest version. **Run this whenever you pull new code!**

### 3. Create a New Migration (when you change models)

```bash
cd backend
alembic revision --autogenerate -m "Add new column to users table"
```

This creates a new migration file based on changes to your models in `src/models/database.py`.

## Common Scenarios

### Scenario 1: I Just Pulled New Code

```bash
cd backend
alembic upgrade head
```

This ensures your local database has all the latest changes.

### Scenario 2: I Added a New Column to a Model

1. **Edit your model** in `src/models/database.py`:

   ```python
   class User(Base):
       # ... existing columns ...
       new_column = Column(String(100), nullable=True)  # Your new column
   ```

2. **Generate migration**:

   ```bash
   cd backend
   alembic revision --autogenerate -m "Add new_column to users table"
   ```

3. **Review the generated migration file** in `migrations/versions/`:

   ```python
   def upgrade() -> None:
       op.add_column('users', sa.Column('new_column', sa.String(100), nullable=True))

   def downgrade() -> None:
       op.drop_column('users', 'new_column')
   ```

4. **Apply the migration**:

   ```bash
   alembic upgrade head
   ```

5. **Commit both the model change AND the migration file** to Git

### Scenario 3: I Want to Rollback a Migration

```bash
cd backend
alembic downgrade -1  # Go back one migration
# OR
alembic downgrade <revision_id>  # Go back to specific revision
```

### Scenario 4: Check Migration History

```bash
cd backend
alembic history --verbose
```

This shows all migrations and their status.

## File Structure

```
backend/
├── alembic.ini              # Alembic configuration
├── migrations/
│   ├── env.py              # Migration environment setup
│   ├── script.py.mako      # Template for new migrations
│   └── versions/           # All migration files
│       ├── e7846b764fa8_initial_migration.py
│       ├── 73c9ac638200_migration_template.py
│       └── 10d8617db727_add_last_login_to_user_table.py
└── src/models/database.py  # Your SQLAlchemy models
```

## Helper Scripts

We've created some helper scripts to make this easier:

### Using the Migration Script

```bash
cd backend

# Apply all migrations
python migrate.py upgrade

# Create a new migration
python migrate.py create "Add email verification to users"
```

### Automatic Migrations on Startup

Our FastAPI app automatically runs migrations when it starts:

```python
@app.on_event("startup")
async def startup_event():
    """Run database migrations on startup"""
    try:
        run_migrations()
    except Exception as e:
        print(f"Failed to run migrations: {e}")
```

## Best Practices

### ✅ DO:

- **Always review generated migrations** before applying them
- **Test migrations on a copy of production data** before deploying
- **Include descriptive messages** when creating migrations
- **Commit migrations with your model changes** in the same PR
- **Run migrations before starting development** each day

### ❌ DON'T:

- **Never edit migration files after they've been committed** (create a new one instead)
- **Don't delete migration files** (they're needed for rollbacks)
- **Don't skip migrations** (always run them in order)
- **Don't make breaking changes** without a migration plan

## Troubleshooting

### Problem: "Target database is not up to date"

**Solution**: Run `alembic upgrade head`

### Problem: "Can't locate revision identified by 'xxxxx'"

**Solution**: Someone deleted a migration file. Check Git history and restore it.

### Problem: Migration fails halfway through

**Solution**:

1. Check the error message
2. Fix the issue (usually in the migration file)
3. Run `alembic upgrade head` again

### Problem: Database is ahead of migrations

**Solution**:

```bash
# Mark current database state as up to date
alembic stamp head
```

### Problem: Need to see what SQL will be executed

**Solution**:

```bash
alembic upgrade head --sql  # Shows SQL without executing
```

## Environment Setup

Make sure your `.env` file has the correct database settings:

```env
DATABASE_URL=mysql+pymysql://root:password@host:3306/code_translator
DB_HOST=your-db-host
DB_USER=root
DB_PASSWORD=your-password
DB_NAME=code_translator
```

## Integration with Our Project

Our project integrates Alembic in several ways:

1. **Development**: Use `alembic` commands directly for local development
2. **Production**: Migrations run automatically via `cloudbuild.yaml`
3. **CI/CD**: Cloud Build runs migrations before deploying the API

## Useful Commands Summary

```bash
# Check current migration status
alembic current

# Apply all pending migrations
alembic upgrade head

# Create new migration from model changes
alembic revision --autogenerate -m "Description"

# View migration history
alembic history

# Rollback one migration
alembic downgrade -1

# Show SQL without executing
alembic upgrade head --sql

# Mark database as up to date without running migrations
alembic stamp head
```

## Questions?

If you run into issues:

1. Check if your database connection works: `curl http://localhost:8000/db-status`
2. Look at the Alembic logs for error details
3. Ask the team in Slack/Discord
4. Check the [Alembic documentation](https://alembic.sqlalchemy.org/en/latest/)

Remember: **When in doubt, ask before running migrations on shared databases!**
