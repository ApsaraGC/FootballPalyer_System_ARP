
"""
Entry point for the Football Player Rating System API.

Starts the Flask development server.
"""

from backend.app import create_app


# Create the Flask application.
app = create_app()


if __name__ == "__main__":

    # Start the API server.
    app.run(
        host="127.0.0.1",
        port=5055,
        debug=False
    )
