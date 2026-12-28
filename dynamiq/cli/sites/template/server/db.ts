import pg from "pg";

// DATABASE_URL asks for a verified TLS connection, and the certificate it is checked against is
// in NODE_EXTRA_CA_CERTS. Both are set by Dynamiq.
export const db = new pg.Pool({
  connectionString: process.env.DATABASE_URL,
  max: 5,
});
