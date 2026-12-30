# User guide

How to sign in, add filings, search them and ask questions with cited answers.

**Status: placeholder.** This document is written as the features it describes are built, and will be complete by the 1.0 release.

## Your username and password

- Your username is the same in capitals and small letters: `Ada` and `ada` are one account.
- A password has at least 15 characters. A few unrelated words work well. Well-known passwords, and ones made mostly from your username or the product's name, are refused.
- You can change your password on the Account page. You need the current one. Your keys and chats stay, and you are signed out on every other browser.
- The check runs in your browser, and the server never sees your password. If you lose it, nobody can open your vault: an admin can let you set a new password, but your vault starts empty, and your stored chats can only be opened with the old password (see "Your chats").

## Your vault

Your own LLM provider keys and your EDGAR identity are kept in your vault. Your browser encrypts it before it is stored, and the server cannot open it. When you use a feature that needs one of your keys, your browser sends that key with the request; the server uses it and does not store it.

- Signing in opens the vault on that browser. It stays open when you reload the page, open another tab or restart the browser, until the session ends.
- Signing out locks it at once in every tab of that browser.
- It is as safe as the browser you are signed in on. On a computer that others use, sign out before you leave.
- In a private window, or if your browser is set to store nothing, you have to sign in again after every reload.
- You can change your vault in several tabs and browsers; no change is lost.
- Changing your password keeps everything in the vault.

## Your chats

The Chat page keeps your conversations, so you can go on with one later or on another computer. The list on the page shows them by their first question.

- **Who can read them.** Your browser encrypts every question and answer before it is stored, with the same key as your vault. The stored text can only be opened by you, after you sign in. The server does see when you chatted, how many questions you asked and how long the texts are.
- **While a question is answered,** the server and the LLM provider see it, together with up to ten earlier questions and answers of the same conversation. The server does not store them in readable form.
- **What is stored:** finished answers, with their sources. An answer you cancelled, or one that failed, is not stored. Very long source passages may be shortened.
- **Deleting.** You can delete one conversation or all of them on the Chat page. They are gone at once and cannot be brought back; copies in your company's backups stay encrypted and go when those backups expire. If the conversation is open in another tab, that tab can no longer add to it.
- **If the page says that a turn is not stored yet,** it is still on the page. Choose "Try again", or ask the next question. Leaving the page loses it.
- **Changing your password keeps your chats.** You open them with the new password.
- **If you forgot your password** and set a new one with a link from an admin, your old chats disappear from the list, because only the old password opens them. They are kept for 30 days in case you remember it, and then deleted. Until then the Chat page shows how many there are and the day they will be deleted. Enter the old password there to bring them back: your browser opens them and encrypts them again with your new key. Keep the page open until it says that they are back. If it stops halfway, what came back stays; enter the old password again for the rest. Wrong attempts count like failed sign-ins. You can also delete these chats at once.
- **Export all** saves every chat in the list to a file on your computer: questions, answers, sources and dates, in JSON. Your browser makes the file. **It is not encrypted,** so keep it somewhere safe. Chats that still wait for an old password are not in it. A long history can take some minutes.
- Questions on the Ask page and searches are not stored. Neither are chats with `sec-rag rag chat` on the server.

## What you can do

Everybody with an account can search, ask questions, add filings, and follow and cancel the ingests they started themselves. An admin can also delete filings (one, or several ticked on the Filings page; a deleted filing is gone for everybody until somebody adds it again), invite and manage people on the Admin page, refresh the model catalogue, and see and cancel everybody's ingests, including which companies they cover.

If your role changes, it takes effect at once; you do not have to sign in again.

Only an admin can delete an account. If yours is to be deleted, export the chats you want to keep first: afterwards nobody can read them, and nothing brings them back.

## Staying signed in and signing out

You stay signed in on a browser until you sign out, unless your company has set a time limit. Browsers forget a sign-in after 400 days in which you did not open the page.

- **Sign out** ends the session on this browser only.
- **Sign out everywhere** ends it on every browser where you are signed in. Use it if you have lost a device.
- Changing your password signs you out everywhere except on the browser where you changed it.
- If your session ends while a page is open, for example because you signed out everywhere on another device or an admin disabled your account, the page shows the sign-in form at its next request.
- If the page says that the server did not confirm the sign-out, you may still be signed in. Try again before you leave a shared computer.
