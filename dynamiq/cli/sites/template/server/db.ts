import pg from "pg";

// DATABASE_URL asks for a verified TLS connection, and the certificate it is checked against is
// in NODE_EXTRA_CA_CERTS. Both are set by Dynamiq.
export const db = new pg.Pool({
  connectionString: process.env.DATABASE_URL,
  max: 5,
});

// inTransaction runs the statements that `work` sends through its client all or not at all: it commits
// them once `work` is done, and undoes them when it throws.
export async function inTransaction<T>(work: (client: pg.PoolClient) => Promise<T>): Promise<T> {
  const client = await db.connect();
  let broken = false;
  try {
    await client.query("BEGIN");
    const result = await work(client);
    await client.query("COMMIT");
    return result;
  } catch (err) {
    await client.query("ROLLBACK").catch(() => (broken = true));
    throw err;
  } finally {
    client.release(broken);
  }
}

// A connection that breaks while idle, such as when the database restarts, is replaced by the
// pool. Without this listener Node would stop the whole site on it.
db.on("error", (err) => {
  console.error(`An idle database connection failed: ${err.message}`);
});
