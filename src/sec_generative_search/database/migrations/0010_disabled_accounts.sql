-- Version 10 (D65; WI-2.8): an admin can disable an account and enable it again. A
-- disabled account keeps everything it has and cannot sign in.
-- NULL: in use. The app has its rights on the whole table (0002).
ALTER TABLE users ADD COLUMN disabled_at timestamptz;
