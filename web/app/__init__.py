from flask import Flask

from .extensions import db


def create_app():
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB max upload
    app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///plant_detector.db"

    db.init_app(app)

    from . import models  # noqa: F401 (registers the tables)
    with app.app_context():
        db.create_all()

    from .routes import main
    app.register_blueprint(main)

    return app