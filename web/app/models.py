from datetime import datetime, timezone

from .extensions import db


def utc_now():
    return datetime.now(timezone.utc)


class User(db.Model):
    __tablename__ = "users"
    __table_args__ = (
        db.CheckConstraint("role IN ('user', 'expert', 'admin')", name="valid_role"),
    )

    id = db.Column(db.Integer, primary_key=True)
    # Empty until the first sign-in, so an admin can create a user by email
    google_id = db.Column(db.String(255), unique=True, nullable=True)
    email = db.Column(db.String(255), unique=True, nullable=False)
    name = db.Column(db.String(120))
    role = db.Column(db.String(20), nullable=False, default="user")
    is_suspended = db.Column(db.Boolean, nullable=False, default=False)
    created_at = db.Column(db.DateTime, nullable=False, default=utc_now)

    # Deleting a user deletes their checks and linked submissions (GDPR, US5)
    checks = db.relationship("Check", back_populates="user", cascade="all, delete-orphan")
    submissions = db.relationship(
        "Submission", back_populates="user",
        foreign_keys="Submission.user_id", cascade="all, delete-orphan",
    )


class Check(db.Model):
    __tablename__ = "checks"
    __table_args__ = (
        db.CheckConstraint(
            "status IN ('ok', 'low_confidence', 'other', 'recognition_only')",
            name="valid_check_status",
        ),
    )

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id", ondelete="CASCADE"), nullable=False)
    label = db.Column(db.String(100), nullable=False)
    confidence = db.Column(db.Float, nullable=False)
    status = db.Column(db.String(20), nullable=False)
    created_at = db.Column(db.DateTime, nullable=False, default=utc_now)
    # No photo column: photos sent for a check are never stored (GDPR)

    user = db.relationship("User", back_populates="checks")
    rating = db.relationship("Rating", back_populates="check",
                             uselist=False, cascade="all, delete-orphan")


class Rating(db.Model):
    __tablename__ = "ratings"
    __table_args__ = (
        db.CheckConstraint("stars BETWEEN 1 AND 5", name="stars_1_to_5"),
    )

    id = db.Column(db.Integer, primary_key=True)
    check_id = db.Column(db.Integer, db.ForeignKey("checks.id", ondelete="CASCADE"),
                         unique=True, nullable=False)
    stars = db.Column(db.Integer, nullable=False)
    review = db.Column(db.Text)
    created_at = db.Column(db.DateTime, nullable=False, default=utc_now)

    check = db.relationship("Check", back_populates="rating")


class Submission(db.Model):
    __tablename__ = "submissions"
    __table_args__ = (
        db.CheckConstraint("status IN ('pending', 'approved', 'rejected')",
                           name="valid_submission_status"),
    )

    id = db.Column(db.Integer, primary_key=True)
    # Set to NULL when approved, so the photo is no longer linked to the person
    user_id = db.Column(db.Integer, db.ForeignKey("users.id", ondelete="CASCADE"), nullable=True)
    image_path = db.Column(db.String(255), nullable=False)
    suggested_label = db.Column(db.String(100))
    final_label = db.Column(db.String(100))
    status = db.Column(db.String(20), nullable=False, default="pending")
    consent_at = db.Column(db.DateTime, nullable=False)  # proof of consent
    # If the expert's account is deleted, the review stays but the reviewer is cleared
    reviewed_by = db.Column(db.Integer, db.ForeignKey("users.id", ondelete="SET NULL"),
                            nullable=True)
    reviewed_at = db.Column(db.DateTime)
    created_at = db.Column(db.DateTime, nullable=False, default=utc_now)

    user = db.relationship("User", back_populates="submissions", foreign_keys=[user_id])
    reviewer = db.relationship("User", foreign_keys=[reviewed_by])