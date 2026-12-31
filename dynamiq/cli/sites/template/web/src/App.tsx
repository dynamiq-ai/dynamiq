import { type FormEvent, useEffect, useState } from "react";

import { api, type ApiError } from "./api";

type Item = { id: string; text: string; created_by_email: string; created_at: string };

export function App() {
  const [me, setMe] = useState<{ name: string; email: string }>();
  const [items, setItems] = useState<Item[]>([]);
  const [text, setText] = useState("");
  const [error, setError] = useState<ApiError>();

  useEffect(() => {
    void api<{ name: string; email: string }>("/api/me").then((r) => setMe(r.data));
    void api<Item[]>("/api/items").then((r) => (r.error ? setError(r.error) : setItems(r.data ?? [])));
  }, []);

  async function add(event: FormEvent) {
    event.preventDefault();
    const r = await api<Item>("/api/items", { method: "POST", body: JSON.stringify({ text }) });
    if (r.error) {
      setError(r.error);
      return;
    }
    setError(undefined);
    setText("");
    setItems((current) => [r.data!, ...current]);
  }

  return (
    <main>
      <h1>My site</h1>
      {me && <p className="muted">Signed in as {me.name || me.email}</p>}
      <form onSubmit={add}>
        <input value={text} onChange={(e) => setText(e.target.value)} placeholder="Add an item" maxLength={500} />
        <button type="submit" disabled={!text.trim()}>
          Add
        </button>
      </form>
      {error && (
        <p className="error">
          {error.message} {error.url && <a href={error.url}>Open in Dynamiq</a>}
        </p>
      )}
      <ul>
        {items.map((item) => (
          <li key={item.id}>
            {item.text} <span className="muted">by {item.created_by_email}</span>
          </li>
        ))}
      </ul>
    </main>
  );
}
