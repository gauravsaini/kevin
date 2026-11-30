// generate_dataset.mjs — Kevin Phase 1 dataset generator (L2).
//
// Builds the REAL (non-augmented) dataset rows from local fixture pages.
// Every snapshot is extracted with the repo's own extractPlaywrightSnapshot
// (Playwright headless Chromium, fixed 1280x720 viewport) from fixture HTML
// embedded in this file. No external sites, no logins, no production or
// personal data. Fixture HTML is fully self-contained (inline CSS, no
// external resources), so extraction is deterministic on the box.
//
// Goal-template rule (DESIGN-HEAD.md section 3.1): goal_template is the
// goal with every double-quoted literal's CONTENT replaced by {}, quotes
// preserved (DESIGN example: type "{}" into "{}" and press enter). Literals are
// ALWAYS double-quoted; goals never contain single quotes (apostrophes
// included — write "do not", never "don't"). The rule is templateOf()
// below; the split script reuses it through the exported PAGE_DEFS.
//
// URL/title labelling: page.setContent reports about:blank, so each row
// carries the page's CANONICAL fixture url/title from PAGE_DEFS. Elements
// and rects are verbatim Playwright extraction; only url/title are
// canonical labels. This is declared here and in L2-REPORT.md.
//
// Determinism: fixed seed accepted for pipeline uniformity (generation
// itself uses no RNG — HTML + extraction are deterministic). The split /
// augmentation RNG lives in split_dataset.mjs (seed 42). Re-running the
// pipeline (this script, then split_dataset.mjs) must reproduce identical
// output SHAs; L2 verified that by running the pipeline twice.
//
// Usage (repo root, audit env, see AUDIT-BASELINE.md section 7):
//   corepack pnpm exec tsx scripts/generate_dataset.mjs --seed 42
// Writes data/dataset.jsonl with REAL rows only (no `split` field — the
// split script assigns splits and appends train-only augmentations).
//
// Source-1 note: the 9 asserted tuples in tests/decision-model.test.ts
// and tests/decision-engine.test.ts were inspected and contribute ZERO
// rows: the navigate/scroll/done cases have no elements and target real
// external hosts (unusable under the fixture-host rule without
// fabrication), and the remaining snapshots are 2-4 hand-made candidates
// with no page context. AUDIT-BASELINE.md section 2 classifies them as
// seed/regression cases, not training data, and DESIGN section 3.3 routes
// the weight to sources 2-3 when extractable tuples are < 100. The
// equivalent scenarios are covered by fixture pages below. Source label
// for fixture-extracted rows is 'harness' (Playwright-driven fixture
// pages, DESIGN source 2); 'synthetic' is reserved for split-time
// augmentation copies (split_dataset.mjs), which is what the G1 oracle's
// augmented:real ratio counts.

import { chromium } from 'playwright';
import { extractPlaywrightSnapshot } from '../packages/playwright/cdp-perception.js';
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { fileURLToPath } from 'node:url';

export const SEED = 42;

// Canonical candidateText, mirroring packages/core/ai/nano-client.ts:
// [text, ariaLabel, name, placeholder, title].filter(Boolean).join(' ').
// The extractor never emits ariaLabel/title, so on real snapshots this is
// [text, name, placeholder]. Used for the within-page uniqueness assert.
export function candidateTextOf(el) {
  return [el.text, el.ariaLabel, el.name, el.placeholder, el.title]
    .filter(Boolean)
    .join(' ')
    .slice(0, 200);
}

export function templateOf(goal) {
  return goal.replace(/"[^"]*"/g, '"{}"');
}

const CSS = [
  'body{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;font-size:14px;line-height:1.4;margin:16px;color:#1a1a1a;background:#fff}',
  'h1{font-size:20px;margin:0 0 10px}h2{font-size:16px;margin:14px 0 6px}',
  'button,input,select,textarea{font:inherit;padding:7px 10px;margin:5px;border:1px solid #999;border-radius:4px;background:#fff}',
  'button{cursor:pointer;background:#f0f0f0}',
  'a{color:#0b57d0;margin:5px}',
  '.row{display:flex;align-items:center;gap:6px;margin:3px 0}',
  '.card{border:1px solid #ccc;border-radius:6px;padding:10px;margin:8px 0}',
  'label{margin:5px}',
  'input[type=checkbox],input[type=radio]{width:16px;height:16px;padding:0}',
  'input:disabled,button:disabled{opacity:.55}',
].join('\n');

function page(body) {
  return `<!doctype html><html><head><meta charset="utf-8"><style>${CSS}</style></head><body>${body}</body></html>`;
}

// Goal tuple: [goal, action, goldKey|null, goldText|null]
// goldKey names a data-gold attribute in the page HTML; null for the five
// no-target actions (navigate, scroll, extract, back, done). goldText is
// set only for `type` actions (the literal typed); null otherwise.
// Paraphrase maps: base goal_template -> paraphrase goal_template with the
// SAME number of {} slots. Paraphrase templates are registered in the same
// global uniqueness check as real templates (a paraphrase colliding with
// another page's real template would leak across the split).

export const PAGE_DEFS = [
  {
    pageKey: 'todo-app#/all',
    url: 'https://example.test/todo#/all',
    title: 'Todo',
    slug: 'todo-all',
    html: page(`
<h1>My Tasks</h1>
<div class="row"><input data-gold="new-task" id="new-task" type="text" placeholder="Add a new task" aria-label="New task"><button data-gold="add-task">Add Task</button></div>
<div class="row"><input data-gold="search-tasks" type="search" placeholder="Filter tasks" aria-label="Filter tasks"></div>
<div class="row"><input data-gold="task-1" id="t1" type="checkbox"><label for="t1">Buy milk</label><button data-gold="del-1" aria-label="Delete Buy milk">Delete</button></div>
<div class="row"><input data-gold="task-2" id="t2" type="checkbox"><label for="t2">Call the dentist</label><button data-gold="del-2" aria-label="Delete Call the dentist">Delete</button></div>
<div class="row"><input data-gold="task-3" id="t3" type="checkbox"><label for="t3">Finish the report</label><button data-gold="del-3" aria-label="Delete Finish the report">Delete</button></div>
<div class="row"><input data-gold="task-4" id="t4" type="checkbox"><label for="t4">Water the plants</label><button data-gold="del-4" aria-label="Delete Water the plants">Delete</button></div>
<div class="row"><button data-gold="filter-all">All</button><button data-gold="filter-active">Active</button><button data-gold="filter-done">Completed</button></div>
<div class="row"><button data-gold="clear-done">Clear completed</button><a data-gold="help" href="#/help">Help</a><select data-gold="sort-order" aria-label="Sort tasks"><option>Date</option><option>Priority</option><option>Name</option></select></div>`),
    goals: () => [
      ['Click the "Add Task" button', 'click', 'add-task'],
      ['Tick the box beside "Buy milk"', 'click', 'task-1'],
      ['Mark "Call the dentist" as finished', 'click', 'task-2'],
      ['Check off "Finish the report"', 'click', 'task-3'],
      ['Put a tick next to "Water the plants"', 'click', 'task-4'],
      ['Remove "Buy milk" from the list', 'click', 'del-1'],
      ['Delete the "Call the dentist" entry', 'click', 'del-2'],
      ['Bin the "Finish the report" task', 'click', 'del-3'],
      ['Show only the "Active" tasks', 'click', 'filter-active'],
      ['Switch the filter to "Completed"', 'click', 'filter-done'],
      ['Display every task again', 'click', 'filter-all'],
      ['Wipe all the finished tasks at once', 'click', 'clear-done'],
      ['Open the "Help" page', 'click', 'help'],
      ['Change how tasks are ordered', 'click', 'sort-order'],
      ['Type "Buy birthday cake" into the new-task box', 'type', 'new-task', 'Buy birthday cake'],
      ['Enter "Book flights" in the task field', 'type', 'new-task', 'Book flights'],
      ['Write "Read chapter 4" as a new task', 'type', 'new-task', 'Read chapter 4'],
      ['Add the words "Pay the electricity bill" to the task box', 'type', 'new-task', 'Pay the electricity bill'],
      ['Type "Gym at 6pm" into the new-task field', 'type', 'new-task', 'Gym at 6pm'],
      ['Put "Email the landlord" in the new task input', 'type', 'new-task', 'Email the landlord'],
      ['Hover over the checkbox for "Call the dentist"', 'hover', 'task-2'],
      ['Rest the pointer on "Clear completed"', 'hover', 'clear-done'],
      ['Move the mouse over the "Help" link', 'hover', 'help'],
      ['Hover on the "Add Task" button', 'hover', 'add-task'],
      ['Float over "Water the plants" without clicking', 'hover', 'task-4'],
      ['Press Enter to add the typed task', 'press_key', 'new-task'],
      ['Hit Enter after typing in the new-task box', 'press_key', 'new-task'],
      ['Press the Enter key to submit the task', 'press_key', 'new-task'],
      ['Tap Enter while the task box is focused', 'press_key', 'new-task'],
      ['Press Escape to leave the task field', 'press_key', 'new-task'],
      ['Go to the statistics page for this app', 'navigate', null],
      ['Open the settings section of the todo app', 'navigate', null],
      ['Navigate to the archived tasks view', 'navigate', null],
      ['Scroll down to the bottom of the task list', 'scroll', null],
      ['Scroll up to the top of the page', 'scroll', null],
      ['How many tasks are still active?', 'extract', null],
      ['Read out the names of all incomplete tasks', 'extract', null],
      ['What is written in the new-task box?', 'extract', null],
      ['Go back to the page I came from', 'back', null],
      ['All tasks are handled, wrap up', 'done', null],
    ],
    paraphrases: {
      'Tick the box beside "{}"': 'Put a checkmark beside "{}"',
      'Mark "{}" as finished': 'Flag "{}" as complete',
      'Remove "{}" from the list': 'Take "{}" off the list',
      'Show only the "{}" tasks': 'Narrow the list to "{}" tasks',
      'Type "{}" into the new-task box': 'Key "{}" into the new-task box',
      'Hover over the checkbox for "{}"': 'Hold the pointer over the checkbox for "{}"',
      'Press Enter to add the typed task': 'Hit the Enter key to add the typed task',
    },
  },
  {
    pageKey: 'shop-app#/products',
    url: 'https://example.test/shop#/products',
    title: 'Shop',
    slug: 'shop-products',
    html: page(`
<h1>Product Catalogue</h1>
<div class="row"><input data-gold="search-box" type="search" placeholder="Search products" aria-label="Search products"><button data-gold="search-button">Search</button><button data-gold="clear-search">Clear search</button></div>
<div class="row"><button data-gold="cat-electronics">Electronics</button><button data-gold="cat-home">Home</button><select data-gold="sort-select" aria-label="Sort products"><option>Price</option><option>Name</option><option>Rating</option></select><a data-gold="cart-link" href="#/cart">Cart (2 items)</a></div>
<div class="card"><a data-gold="prod-headphones" href="#/p/headphones">Wireless Headphones</a><span>$79.99</span><button data-gold="add-headphones" aria-label="Add Wireless Headphones to cart">Add to Cart</button><button data-gold="wish-headphones" aria-label="Add Wireless Headphones to wishlist">Wishlist</button><a data-gold="details-headphones" href="#/p/headphones/details" aria-label="Details for Wireless Headphones">Details</a></div>
<div class="card"><a data-gold="prod-keyboard" href="#/p/keyboard">Mechanical Keyboard</a><span>$49.99</span><button data-gold="add-keyboard" aria-label="Add Mechanical Keyboard to cart">Add to Cart</button><button data-gold="wish-keyboard" aria-label="Add Mechanical Keyboard to wishlist">Wishlist</button><a data-gold="details-keyboard" href="#/p/keyboard/details" aria-label="Details for Mechanical Keyboard">Details</a></div>
<div class="card"><a data-gold="prod-mug" href="#/p/mug">Coffee Mug</a><span>$12.50</span><button data-gold="add-mug" aria-label="Add Coffee Mug to cart">Add to Cart</button><button data-gold="wish-mug" aria-label="Add Coffee Mug to wishlist">Wishlist</button><a data-gold="details-mug" href="#/p/mug/details" aria-label="Details for Coffee Mug">Details</a></div>
<div class="card"><a data-gold="prod-lamp" href="#/p/lamp">Desk Lamp</a><span>$34.00</span><button data-gold="add-lamp" aria-label="Add Desk Lamp to cart">Add to Cart</button><button data-gold="wish-lamp" aria-label="Add Desk Lamp to wishlist">Wishlist</button><a data-gold="details-lamp" href="#/p/lamp/details" aria-label="Details for Desk Lamp">Details</a></div>
<div class="row"><a data-gold="prev-page" href="#/products?page=1">Previous</a><a data-gold="next-page" href="#/products?page=3">Next</a></div>`),
    goals: () => [
      ['Add "Wireless Headphones" to the basket', 'click', 'add-headphones'],
      ['Add "Mechanical Keyboard" to the basket', 'click', 'add-keyboard'],
      ['Put "Coffee Mug" in the shopping cart', 'click', 'add-mug'],
      ['Put "Desk Lamp" in the shopping cart', 'click', 'add-lamp'],
      ['View the details for "Wireless Headphones"', 'click', 'details-headphones'],
      ['View the details for "Desk Lamp"', 'click', 'details-lamp'],
      ['Open the "Mechanical Keyboard" product page', 'click', 'prod-keyboard'],
      ['Save "Coffee Mug" for later', 'click', 'wish-mug'],
      ['Sort the products by "price"', 'click', 'sort-select'],
      ['Only show "Electronics" items', 'click', 'cat-electronics'],
      ['Go to the shopping cart', 'click', 'cart-link'],
      ['Move to the next page of products', 'click', 'next-page'],
      ['Go back to the earlier products page', 'click', 'prev-page'],
      ['Run the product search', 'click', 'search-button'],
      ['Search for "earbuds" in the product catalogue', 'type', 'search-box', 'earbuds'],
      ['Look up "keyboard" using the search box', 'type', 'search-box', 'keyboard'],
      ['Find "lamp" on this shop page', 'type', 'search-box', 'lamp'],
      ['Type "mug" to search the catalogue', 'type', 'search-box', 'mug'],
      ['Enter "headphones" in the product search field', 'type', 'search-box', 'headphones'],
      ['Search the shop for "desk stand"', 'type', 'search-box', 'desk stand'],
      ['Hover over "Wireless Headphones" to see a quick preview', 'hover', 'prod-headphones'],
      ['Rest the cursor on "Mechanical Keyboard" to peek at it', 'hover', 'prod-keyboard'],
      ['Move over "Desk Lamp" without opening it', 'hover', 'add-lamp'],
      ['Point at "Wireless Headphones" to reveal its options', 'hover', 'wish-headphones'],
      ['Hover the "Search" button to check its tooltip', 'hover', 'search-button'],
      ['Press Enter to run the product search', 'press_key', 'search-box'],
      ['Hit Enter in the search box to look for items', 'press_key', 'search-box'],
      ['Press Enter after typing a product name', 'press_key', 'search-box'],
      ['Tap the Enter key to search', 'press_key', 'search-box'],
      ['Press Escape to clear the search box', 'press_key', 'search-box'],
      ['Go to the returns portal', 'navigate', null],
      ['Open the delivery information page', 'navigate', null],
      ['Head to the gift cards section', 'navigate', null],
      ['Scroll down to see more products', 'scroll', null],
      ['Scroll back up to the product filters', 'scroll', null],
      ['How much does the "Wireless Headphones" cost?', 'extract', null],
      ['List every product name on this page', 'extract', null],
      ['What is the cheapest item shown?', 'extract', null],
      ['Return to the previous screen', 'back', null],
      ['Shopping is finished, close up here', 'done', null],
    ],
    paraphrases: {
      'Add "{}" to the basket': 'Drop "{}" into the basket',
      'View the details for "{}"': 'See the full details of "{}"',
      'Search for "{}" in the product catalogue': 'Hunt for "{}" in the product catalogue',
      'Hover over "{}" to see a quick preview': 'Linger over "{}" for a quick preview',
      'Press Enter to run the product search': 'Confirm the product search with Enter',
      'Only show "{}" items': 'Limit the listing to "{}" items',
    },
  },
  {
    pageKey: 'shop-app#/cart',
    url: 'https://example.test/shop#/cart',
    title: 'Shopping Cart',
    slug: 'shop-cart',
    html: page(`
<h1>Your Cart</h1>
<div class="card"><a data-gold="item-1" href="#/p/headphones">Wireless Headphones</a><span>$79.99</span><select data-gold="qty-1" aria-label="Quantity for Wireless Headphones"><option>1</option><option>2</option><option>3</option></select><button data-gold="remove-1" aria-label="Remove Wireless Headphones from cart">Remove</button><button data-gold="save-1" aria-label="Save Wireless Headphones for later">Save for later</button></div>
<div class="card"><a data-gold="item-2" href="#/p/mug">Coffee Mug</a><span>$12.50</span><select data-gold="qty-2" aria-label="Quantity for Coffee Mug"><option>1</option><option>2</option><option>3</option></select><button data-gold="remove-2" aria-label="Remove Coffee Mug from cart">Remove</button><button data-gold="save-2" aria-label="Save Coffee Mug for later">Save for later</button></div>
<div class="row"><input data-gold="coupon-input" type="text" placeholder="Coupon code" aria-label="Coupon code"><button data-gold="apply-coupon">Apply coupon</button></div>
<div class="row"><input data-gold="gift-wrap" id="gw" type="checkbox"><label for="gw">Gift wrap this order</label><select data-gold="delivery-select" aria-label="Delivery speed"><option>Standard</option><option>Express</option><option>Overnight</option></select></div>
<div class="row"><span>Subtotal: $92.49</span></div>
<div class="row"><button data-gold="checkout">Checkout</button><a data-gold="continue-shopping" href="#/products">Continue shopping</a><button data-gold="clear-cart">Clear cart</button><a data-gold="help-link" href="#/help/delivery">Delivery help</a></div>`),
    goals: () => [
      ['Remove "Wireless Headphones" from the cart', 'click', 'remove-1'],
      ['Remove "Coffee Mug" from the cart', 'click', 'remove-2'],
      ['Change the quantity of "Wireless Headphones"', 'click', 'qty-1'],
      ['Change the quantity of "Coffee Mug"', 'click', 'qty-2'],
      ['Keep "Wireless Headphones" for another time', 'click', 'save-1'],
      ['Keep "Coffee Mug" for another time', 'click', 'save-2'],
      ['Apply the discount code', 'click', 'apply-coupon'],
      ['Tick the gift wrap option', 'click', 'gift-wrap'],
      ['Pick a delivery speed', 'click', 'delivery-select'],
      ['Proceed to payment', 'click', 'checkout'],
      ['Keep browsing the shop', 'click', 'continue-shopping'],
      ['Empty the whole cart', 'click', 'clear-cart'],
      ['Read the delivery help', 'click', 'help-link'],
      ['Open "Wireless Headphones" again to review it', 'click', 'item-1'],
      ['Enter coupon code "SAVE10"', 'type', 'coupon-input', 'SAVE10'],
      ['Type the voucher "FREESHIP" into the coupon box', 'type', 'coupon-input', 'FREESHIP'],
      ['Apply code "WELCOME20" for a discount', 'type', 'coupon-input', 'WELCOME20'],
      ['Put "SPRING15" in the discount field', 'type', 'coupon-input', 'SPRING15'],
      ['Key in the promo code "STUDENT5"', 'type', 'coupon-input', 'STUDENT5'],
      ['Use coupon "HOLIDAY25" at checkout', 'type', 'coupon-input', 'HOLIDAY25'],
      ['Hover over "Coffee Mug" to see its details', 'hover', 'item-2'],
      ['Rest the pointer over the "Checkout" button', 'hover', 'checkout'],
      ['Move the mouse over "Coffee Mug" before removing it', 'hover', 'remove-2'],
      ['Hover on the quantity selector for "Wireless Headphones"', 'hover', 'qty-1'],
      ['Float the cursor over "Continue shopping"', 'hover', 'continue-shopping'],
      ['Press Enter to apply the coupon', 'press_key', 'coupon-input'],
      ['Hit Enter after entering the discount code', 'press_key', 'coupon-input'],
      ['Press the Enter key to redeem the voucher', 'press_key', 'coupon-input'],
      ['Tap Enter to submit the coupon', 'press_key', 'coupon-input'],
      ['Press Escape to exit the coupon field', 'press_key', 'coupon-input'],
      ['Go to the order tracking page', 'navigate', null],
      ['Open the store locator', 'navigate', null],
      ['Visit the warranty information page', 'navigate', null],
      ['Scroll down to the order summary', 'scroll', null],
      ['Scroll up to the cart items', 'scroll', null],
      ['What is the cart subtotal?', 'extract', null],
      ['How many items are in the cart?', 'extract', null],
      ['List the names of everything in the cart', 'extract', null],
      ['Go back one page', 'back', null],
      ['The cart is sorted, I am finished here', 'done', null],
    ],
    paraphrases: {
      'Remove "{}" from the cart': 'Take "{}" out of the cart',
      'Enter coupon code "{}"': 'Redeem coupon code "{}"',
      'Proceed to payment': 'Move on to the payment step',
      'Hover over "{}" to see its details': 'Pause over "{}" to see its details',
      'Press Enter to apply the coupon': 'Confirm the coupon with the Enter key',
    },
  },
  {
    pageKey: 'mail-app#/inbox',
    url: 'https://example.test/mail#/inbox',
    title: 'Inbox',
    slug: 'mail-inbox',
    html: page(`
<h1>Inbox</h1>
<div class="row"><button data-gold="compose">Compose</button><input data-gold="search-mail" type="search" placeholder="Search mail" aria-label="Search mail"><button data-gold="search-button">Search</button></div>
<div class="row"><a data-gold="folder-inbox" href="#/inbox">Inbox</a><a data-gold="folder-sent" href="#/sent">Sent</a><a data-gold="folder-drafts" href="#/drafts">Drafts</a><a data-gold="settings-link" href="#/settings">Settings</a></div>
<div class="row"><button data-gold="archive-btn">Archive</button><button data-gold="delete-btn">Delete</button><button data-gold="mark-read-btn">Mark as read</button></div>
<div class="row"><input data-gold="msg-1-check" id="m1" type="checkbox" aria-label="Select Quarterly report ready"><label for="m1">Quarterly report ready</label><a data-gold="msg-1" href="#/msg/1">Quarterly report ready</a><button data-gold="star-1" aria-label="Star Quarterly report ready">Star</button></div>
<div class="row"><input data-gold="msg-2-check" id="m2" type="checkbox" aria-label="Select Lunch on Friday?"><label for="m2">Lunch on Friday?</label><a data-gold="msg-2" href="#/msg/2">Lunch on Friday?</a><button data-gold="star-2" aria-label="Star Lunch on Friday?">Star</button></div>
<div class="row"><input data-gold="msg-3-check" id="m3" type="checkbox" aria-label="Select Your order shipped"><label for="m3">Your order shipped</label><a data-gold="msg-3" href="#/msg/3">Your order shipped</a><button data-gold="star-3" aria-label="Star Your order shipped">Star</button></div>
<div class="row"><input data-gold="msg-4-check" id="m4" type="checkbox" aria-label="Select Meeting notes"><label for="m4">Meeting notes</label><a data-gold="msg-4" href="#/msg/4">Meeting notes</a><button data-gold="star-4" aria-label="Star Meeting notes">Star</button></div>`),
    goals: () => [
      ['Open the message "Quarterly report ready"', 'click', 'msg-1'],
      ['Open the message "Lunch on Friday?"', 'click', 'msg-2'],
      ['Star "Your order shipped"', 'click', 'star-3'],
      ['Star "Meeting notes"', 'click', 'star-4'],
      ['Tick the box for "Quarterly report ready"', 'click', 'msg-1-check'],
      ['Tick the box for "Your order shipped"', 'click', 'msg-3-check'],
      ['Archive the selected messages', 'click', 'archive-btn'],
      ['Move the selected mail to trash', 'click', 'delete-btn'],
      ['Mark the selected mail as read', 'click', 'mark-read-btn'],
      ['Write a new message', 'click', 'compose'],
      ['Open the "Sent" folder', 'click', 'folder-sent'],
      ['Open the "Drafts" folder', 'click', 'folder-drafts'],
      ['Open mailbox settings', 'click', 'settings-link'],
      ['Run the mail search', 'click', 'search-button'],
      ['Search mail for "invoice"', 'type', 'search-mail', 'invoice'],
      ['Find messages about "flights"', 'type', 'search-mail', 'flights'],
      ['Look for mail from "Priya"', 'type', 'search-mail', 'Priya'],
      ['Type "report" into the mail search', 'type', 'search-mail', 'report'],
      ['Search the inbox for "receipt"', 'type', 'search-mail', 'receipt'],
      ['Enter "meeting" to filter messages', 'type', 'search-mail', 'meeting'],
      ['Hover over "Meeting notes" to preview the message', 'hover', 'msg-4'],
      ['Rest the pointer on the "Compose" button', 'hover', 'compose'],
      ['Move the mouse over "Archive" before clicking', 'hover', 'archive-btn'],
      ['Hover on the star for "Lunch on Friday?"', 'hover', 'star-2'],
      ['Float over the "Settings" link', 'hover', 'settings-link'],
      ['Press Enter to search the mailbox', 'press_key', 'search-mail'],
      ['Hit Enter after typing a search term', 'press_key', 'search-mail'],
      ['Press Enter to run the mail search', 'press_key', 'search-mail'],
      ['Tap Enter while searching mail', 'press_key', 'search-mail'],
      ['Press Escape to close the search box', 'press_key', 'search-mail'],
      ['Go to the contacts page', 'navigate', null],
      ['Open the calendar from here', 'navigate', null],
      ['Visit the mail storage settings', 'navigate', null],
      ['Scroll down through the inbox', 'scroll', null],
      ['Scroll up to the newest messages', 'scroll', null],
      ['How many unread messages are there?', 'extract', null],
      ['Who sent the newest message?', 'extract', null],
      ['List the subjects in the inbox', 'extract', null],
      ['Take me back', 'back', null],
      ['Inbox zero reached, all done', 'done', null],
    ],
    paraphrases: {
      'Open the message "{}"': 'Read the message "{}"',
      'Star "{}"': 'Flag "{}" with a star',
      'Search mail for "{}"': 'Hunt through mail for "{}"',
      'Hover over "{}" to preview the message': 'Linger on "{}" to preview the message',
      'Press Enter to search the mailbox': 'Confirm the mailbox search with Enter',
    },
  },
  {
    pageKey: 'mail-app#/compose',
    url: 'https://example.test/mail#/compose',
    title: 'Compose',
    slug: 'mail-compose',
    html: page(`
<h1>New Message</h1>
<div class="row"><label>To</label><input data-gold="to-field" type="email" placeholder="Recipient" aria-label="To"></div>
<div class="row"><label>Cc</label><input data-gold="cc-field" type="email" placeholder="Cc" aria-label="Cc"></div>
<div class="row"><label>Subject</label><input data-gold="subject-field" type="text" placeholder="Subject" aria-label="Subject"></div>
<div class="row"><textarea data-gold="body-field" rows="4" cols="40" placeholder="Write your message" aria-label="Message body"></textarea></div>
<div class="row"><button data-gold="bold-btn">Bold</button><button data-gold="italic-btn">Italic</button><button data-gold="link-btn">Insert link</button><button data-gold="image-btn">Insert image</button></div>
<div class="row"><button data-gold="attach-btn">Attach file</button><select data-gold="priority-select" aria-label="Priority"><option>Normal</option><option>High</option><option>Low</option></select></div>
<div class="row"><button data-gold="send-btn">Send</button><button data-gold="save-draft-btn">Save draft</button><button data-gold="discard-btn">Discard</button></div>`),
    goals: () => [
      ['Send this message now', 'click', 'send-btn'],
      ['Throw away this draft', 'click', 'discard-btn'],
      ['Keep this draft for later', 'click', 'save-draft-btn'],
      ['Attach a file to this message', 'click', 'attach-btn'],
      ['Make the selected text bold', 'click', 'bold-btn'],
      ['Italicise the selected words', 'click', 'italic-btn'],
      ['Add a link to the message', 'click', 'link-btn'],
      ['Insert a picture into the message', 'click', 'image-btn'],
      ['Set the priority to "High"', 'click', 'priority-select'],
      ['Focus the "Cc" field', 'click', 'cc-field'],
      ['Click into the subject line', 'click', 'subject-field'],
      ['Put the cursor in the message body', 'click', 'body-field'],
      ['Open the attachment picker', 'click', 'attach-btn'],
      ['Save a copy before sending', 'click', 'save-draft-btn'],
      ['Address this mail to "sam@example.test"', 'type', 'to-field', 'sam@example.test'],
      ['Add "priya@example.test" as a recipient', 'type', 'to-field', 'priya@example.test'],
      ['Copy "lee@example.test" on this mail', 'type', 'cc-field', 'lee@example.test'],
      ['Give the mail the subject "Friday plans"', 'type', 'subject-field', 'Friday plans'],
      ['Write "See you at noon" in the message body', 'type', 'body-field', 'See you at noon'],
      ['Type "Thanks for the update" as the message', 'type', 'body-field', 'Thanks for the update'],
      ['Hover over "Send" to confirm the button', 'hover', 'send-btn'],
      ['Rest the cursor over "Discard"', 'hover', 'discard-btn'],
      ['Move over "Attach file" to see the hint', 'hover', 'attach-btn'],
      ['Point at "Save draft" without pressing it', 'hover', 'save-draft-btn'],
      ['Hover the priority selector', 'hover', 'priority-select'],
      ['Press Tab to move to the subject line', 'press_key', 'to-field'],
      ['Press Enter to confirm the recipient', 'press_key', 'to-field'],
      ['Press Tab to jump to the next field', 'press_key', 'cc-field'],
      ['Press Escape to close the attachment picker', 'press_key', 'attach-btn'],
      ['Press Enter to send the message', 'press_key', 'send-btn'],
      ['Go to the sent folder after this', 'navigate', null],
      ['Open the address book', 'navigate', null],
      ['Visit the signature settings page', 'navigate', null],
      ['Scroll down to the send button', 'scroll', null],
      ['Scroll up to the recipient field', 'scroll', null],
      ['Who is this message addressed to?', 'extract', null],
      ['What subject line is filled in?', 'extract', null],
      ['Read the draft message body', 'extract', null],
      ['Step back to where I was', 'back', null],
      ['Draft saved and sent, task complete', 'done', null],
    ],
    paraphrases: {
      'Send this message now': 'Dispatch this message right away',
      'Attach a file to this message': 'Add a file attachment to this message',
      'Address this mail to "{}"': 'Send this mail to "{}"',
      'Hover over "{}" to confirm the button': 'Linger over "{}" to confirm the button',
      'Press Tab to move to the subject line': 'Use Tab to reach the subject line',
    },
  },
  {
    pageKey: 'docs-app#/files',
    url: 'https://example.test/docs#/files',
    title: 'Files',
    slug: 'docs-files',
    html: page(`
<h1>My Files</h1>
<div class="row"><input data-gold="search-files" type="search" placeholder="Search files" aria-label="Search files"><button data-gold="search-button">Search</button><button data-gold="new-folder">New folder</button><button data-gold="upload-btn">Upload</button></div>
<div class="row"><input data-gold="folder-name" type="text" placeholder="New folder name" aria-label="New folder name"><select data-gold="sort-select" aria-label="Sort files"><option>Name</option><option>Date</option><option>Size</option></select><button data-gold="view-grid">Grid view</button><button data-gold="view-list">List view</button></div>
<div class="card"><a data-gold="file-1" href="#/f/report">Annual Report.docx</a><button data-gold="share-1" aria-label="Share Annual Report.docx">Share</button><button data-gold="rename-1" aria-label="Rename Annual Report.docx">Rename</button><button data-gold="download-1" aria-label="Download Annual Report.docx">Download</button><button data-gold="trash-1" aria-label="Move Annual Report.docx to trash">Trash</button></div>
<div class="card"><a data-gold="file-2" href="#/f/budget">Budget 2026.xlsx</a><button data-gold="share-2" aria-label="Share Budget 2026.xlsx">Share</button><button data-gold="rename-2" aria-label="Rename Budget 2026.xlsx">Rename</button><button data-gold="download-2" aria-label="Download Budget 2026.xlsx">Download</button><button data-gold="trash-2" aria-label="Move Budget 2026.xlsx to trash">Trash</button></div>
<div class="card"><a data-gold="file-3" href="#/f/photos">Holiday Photos.zip</a><button data-gold="share-3" aria-label="Share Holiday Photos.zip">Share</button><button data-gold="rename-3" aria-label="Rename Holiday Photos.zip">Rename</button><button data-gold="download-3" aria-label="Download Holiday Photos.zip">Download</button><button data-gold="trash-3" aria-label="Move Holiday Photos.zip to trash">Trash</button></div>
<div class="row"><a data-gold="storage-link" href="#/storage">Storage usage</a><button data-gold="empty-trash" disabled>Empty trash</button></div>`),
    goals: () => [
      ['Open the document "Annual Report.docx"', 'click', 'file-1'],
      ['Open the spreadsheet "Budget 2026.xlsx"', 'click', 'file-2'],
      ['Share "Holiday Photos.zip" with the team', 'click', 'share-3'],
      ['Rename "Annual Report.docx"', 'click', 'rename-1'],
      ['Download a copy of "Budget 2026.xlsx"', 'click', 'download-2'],
      ['Bin "Holiday Photos.zip"', 'click', 'trash-3'],
      ['Create a new folder here', 'click', 'new-folder'],
      ['Upload a file from my computer', 'click', 'upload-btn'],
      ['Sort the files by "Date"', 'click', 'sort-select'],
      ['Switch to the grid layout', 'click', 'view-grid'],
      ['Switch to the list layout', 'click', 'view-list'],
      ['Check how much storage is used', 'click', 'storage-link'],
      ['Search through the file list', 'click', 'search-button'],
      ['Share "Budget 2026.xlsx" with a colleague', 'click', 'share-2'],
      ['Search files for "report"', 'type', 'search-files', 'report'],
      ['Find the file named "budget"', 'type', 'search-files', 'budget'],
      ['Look up "photos" in the file list', 'type', 'search-files', 'photos'],
      ['Name the new folder "Project Alpha"', 'type', 'folder-name', 'Project Alpha'],
      ['Call the new folder "Invoices 2026"', 'type', 'folder-name', 'Invoices 2026'],
      ['Type "Archive" as the folder name', 'type', 'folder-name', 'Archive'],
      ['Hover over "Annual Report.docx" for a file preview', 'hover', 'file-1'],
      ['Rest the pointer over "Upload"', 'hover', 'upload-btn'],
      ['Move the mouse over "Share" for the budget file', 'hover', 'share-2'],
      ['Hover on the trash button for "Holiday Photos.zip"', 'hover', 'trash-3'],
      ['Float over "New folder"', 'hover', 'new-folder'],
      ['Press Enter to search the files', 'press_key', 'search-files'],
      ['Hit Enter to create the folder', 'press_key', 'folder-name'],
      ['Press Enter after naming the folder', 'press_key', 'folder-name'],
      ['Tap Enter to run the file search', 'press_key', 'search-files'],
      ['Press Escape to clear the file search', 'press_key', 'search-files'],
      ['Go to the shared-with-me section', 'navigate', null],
      ['Open the trash folder view', 'navigate', null],
      ['Visit the storage upgrade page', 'navigate', null],
      ['Scroll down to the bottom of the file list', 'scroll', null],
      ['Scroll up to the search box', 'scroll', null],
      ['How many files are listed here?', 'extract', null],
      ['What are the names of all the files?', 'extract', null],
      ['Which file is the largest?', 'extract', null],
      ['Head back to the last page', 'back', null],
      ['Files are organised, finishing up', 'done', null],
    ],
    paraphrases: {
      'Open the document "{}"': 'View the document "{}"',
      'Share "{}" with the team': 'Send "{}" to the team',
      'Search files for "{}"': 'Hunt for the file "{}"',
      'Hover over "{}" for a file preview': 'Linger over "{}" for a preview',
      'Press Enter to search the files': 'Confirm the file search with Enter',
    },
  },
  {
    pageKey: 'calendar-app#/week',
    url: 'https://example.test/calendar#/week',
    title: 'Calendar',
    slug: 'cal-week',
    html: page(`
<h1>Week View</h1>
<div class="row"><button data-gold="new-event">New event</button><input data-gold="quick-add" type="text" placeholder="Quick add event" aria-label="Quick add event"><input data-gold="search-events" type="search" placeholder="Search events" aria-label="Search events"></div>
<div class="row"><button data-gold="prev-week">Previous week</button><button data-gold="today-btn">Today</button><button data-gold="next-week">Next week</button><select data-gold="view-select" aria-label="Calendar view"><option>Day</option><option>Week</option><option>Month</option></select><a data-gold="settings-link" href="#/settings">Calendar settings</a></div>
<div class="card"><a data-gold="event-1" href="#/event/1">Team standup</a><span>Mon 9:00</span><button data-gold="edit-1" aria-label="Edit Team standup">Edit</button><button data-gold="del-1" aria-label="Delete Team standup">Delete</button></div>
<div class="card"><a data-gold="event-2" href="#/event/2">Dentist appointment</a><span>Tue 14:30</span><button data-gold="edit-2" aria-label="Edit Dentist appointment">Edit</button><button data-gold="del-2" aria-label="Delete Dentist appointment">Delete</button></div>
<div class="card"><a data-gold="event-3" href="#/event/3">Birthday dinner</a><span>Fri 19:00</span><button data-gold="edit-3" aria-label="Edit Birthday dinner">Edit</button><button data-gold="del-3" aria-label="Delete Birthday dinner">Delete</button></div>
<div class="card"><a data-gold="event-4" href="#/event/4">Flight to Sydney</a><span>Sun 7:15</span><button data-gold="edit-4" aria-label="Edit Flight to Sydney">Edit</button><button data-gold="del-4" aria-label="Delete Flight to Sydney">Delete</button></div>`),
    goals: () => [
      ['Open the event "Team standup"', 'click', 'event-1'],
      ['Open the event "Birthday dinner"', 'click', 'event-3'],
      ['Edit the "Dentist appointment" event', 'click', 'edit-2'],
      ['Cancel the "Flight to Sydney" event', 'click', 'del-4'],
      ['Create a brand new event', 'click', 'new-event'],
      ['Jump to the current day', 'click', 'today-btn'],
      ['Move forward to next week', 'click', 'next-week'],
      ['Look at the previous week', 'click', 'prev-week'],
      ['Change the view to "Month"', 'click', 'view-select'],
      ['Adjust the calendar settings', 'click', 'settings-link'],
      ['Remove "Team standup" from the calendar', 'click', 'del-1'],
      ['Change the details of "Birthday dinner"', 'click', 'edit-3'],
      ['See what is on this "Sunday"', 'click', 'event-4'],
      ['Add an event from the quick box', 'click', 'quick-add'],
      ['Quick-add an event called "Gym session"', 'type', 'quick-add', 'Gym session'],
      ['Add "Call mum" as a quick event', 'type', 'quick-add', 'Call mum'],
      ['Search events for "standup"', 'type', 'search-events', 'standup'],
      ['Find the event named "dinner"', 'type', 'search-events', 'dinner'],
      ['Look for "flight" in the calendar', 'type', 'search-events', 'flight'],
      ['Type "dentist" into the event search', 'type', 'search-events', 'dentist'],
      ['Hover over "Team standup" to see its time', 'hover', 'event-1'],
      ['Rest the pointer beside "New event"', 'hover', 'new-event'],
      ['Move the mouse over "Birthday dinner"', 'hover', 'event-3'],
      ['Hover on the delete button for "Dentist appointment"', 'hover', 'del-2'],
      ['Float over the "Today" button', 'hover', 'today-btn'],
      ['Press Enter to add the quick event', 'press_key', 'quick-add'],
      ['Hit Enter to search the calendar', 'press_key', 'search-events'],
      ['Press Enter after typing an event name', 'press_key', 'quick-add'],
      ['Tap Enter to run the event search', 'press_key', 'search-events'],
      ['Press Escape to clear the event search', 'press_key', 'search-events'],
      ['Go to the tasks app from here', 'navigate', null],
      ['Open the shared calendars page', 'navigate', null],
      ['Visit the holiday calendar settings', 'navigate', null],
      ['Scroll down to the weekend days', 'scroll', null],
      ['Scroll up to Monday morning', 'scroll', null],
      ['What events are on Friday?', 'extract', null],
      ['How many events are this week?', 'extract', null],
      ['What time is the team standup?', 'extract', null],
      ['Move back a page', 'back', null],
      ['Calendar reviewed, wrapping up', 'done', null],
    ],
    paraphrases: {
      'Open the event "{}"': 'Show the event "{}"',
      'Edit the "{}" event': 'Modify the "{}" event',
      'Search events for "{}"': 'Hunt for the event "{}"',
      'Hover over "{}" to see its time': 'Linger over "{}" to see its time',
      'Press Enter to add the quick event': 'Confirm the quick event with Enter',
    },
  },
  {
    pageKey: 'settings-app#/profile',
    url: 'https://example.test/settings#/profile',
    title: 'Profile Settings',
    slug: 'set-profile',
    html: page(`
<h1>Profile Settings</h1>
<div class="row"><label>Display name</label><input data-gold="name-input" type="text" placeholder="Your name" aria-label="Display name" value="Alex Morgan"></div>
<div class="row"><label>Bio</label><textarea data-gold="bio-input" rows="3" cols="40" placeholder="Tell us about yourself" aria-label="Bio"></textarea></div>
<div class="row"><button data-gold="avatar-btn">Upload avatar</button><input data-gold="avatar-file" type="file" aria-label="Avatar file"><button data-gold="remove-photo">Remove photo</button></div>
<div class="row"><select data-gold="timezone-select" aria-label="Timezone"><option>Sydney</option><option>London</option><option>New York</option></select><select data-gold="language-select" aria-label="Language"><option>English</option><option>Spanish</option><option>French</option></select></div>
<div class="row"><button data-gold="save-btn">Save changes</button><button data-gold="cancel-btn">Cancel</button><a data-gold="password-link" href="#/password">Change password</a></div>
<div class="row"><button data-gold="delete-account">Delete account</button><a data-gold="privacy-link" href="#/privacy">Privacy options</a></div>`),
    goals: () => [
      ['Save the profile changes', 'click', 'save-btn'],
      ['Throw away the profile edits', 'click', 'cancel-btn'],
      ['Upload a new avatar picture', 'click', 'avatar-btn'],
      ['Pick a file for the avatar', 'click', 'avatar-file'],
      ['Get rid of the current photo', 'click', 'remove-photo'],
      ['Change the timezone to "London"', 'click', 'timezone-select'],
      ['Switch the language to "Spanish"', 'click', 'language-select'],
      ['Open the password change form', 'click', 'password-link'],
      ['Review the privacy options', 'click', 'privacy-link'],
      ['Close this account for good', 'click', 'delete-account'],
      ['Edit the display name field', 'click', 'name-input'],
      ['Click into the bio box', 'click', 'bio-input'],
      ['Confirm the new profile details', 'click', 'save-btn'],
      ['Abandon the unsaved changes', 'click', 'cancel-btn'],
      ['Set the display name to "Alexandra Morgan"', 'type', 'name-input', 'Alexandra Morgan'],
      ['Change the name to "Sam Taylor"', 'type', 'name-input', 'Sam Taylor'],
      ['Write "Coffee lover and cyclist" as the bio', 'type', 'bio-input', 'Coffee lover and cyclist'],
      ['Put "Product designer in Melbourne" in the bio', 'type', 'bio-input', 'Product designer in Melbourne'],
      ['Enter "Hello, I am Alex" as the bio text', 'type', 'bio-input', 'Hello, I am Alex'],
      ['Type "Alex M." into the name field', 'type', 'name-input', 'Alex M.'],
      ['Hover over "Save changes" before saving', 'hover', 'save-btn'],
      ['Rest the cursor on "Delete account"', 'hover', 'delete-account'],
      ['Move over "Upload avatar"', 'hover', 'avatar-btn'],
      ['Point at "Cancel" without clicking it', 'hover', 'cancel-btn'],
      ['Hover the timezone selector', 'hover', 'timezone-select'],
      ['Press Enter to save the profile', 'press_key', 'name-input'],
      ['Hit Enter after editing the name', 'press_key', 'name-input'],
      ['Press Enter to confirm the bio', 'press_key', 'bio-input'],
      ['Tap Enter while in the name field', 'press_key', 'name-input'],
      ['Press Escape to undo the name edit', 'press_key', 'name-input'],
      ['Go to the notification settings', 'navigate', null],
      ['Open the billing settings page', 'navigate', null],
      ['Visit the connected apps page', 'navigate', null],
      ['Scroll down to the danger zone', 'scroll', null],
      ['Scroll up to the name field', 'scroll', null],
      ['What display name is currently saved?', 'extract', null],
      ['Which timezone is selected?', 'extract', null],
      ['Is a profile photo set?', 'extract', null],
      ['Jump back to the previous view', 'back', null],
      ['Profile updated, all finished', 'done', null],
    ],
    paraphrases: {
      'Save the profile changes': 'Store the profile changes',
      'Set the display name to "{}"': 'Use "{}" as the display name',
      'Hover over "{}" before saving': 'Linger over "{}" before saving',
      'Press Enter to save the profile': 'Confirm the profile save with Enter',
      'Change the timezone to "{}"': 'Set the timezone to "{}"',
    },
  },
  {
    pageKey: 'settings-app#/notifications',
    url: 'https://example.test/settings#/notifications',
    title: 'Notification Settings',
    slug: 'set-notifs',
    html: page(`
<h1>Notification Settings</h1>
<div class="row"><input data-gold="toggle-email" id="ne" type="checkbox" aria-label="Toggle Email notifications"><label for="ne">Email notifications</label></div>
<div class="row"><input data-gold="toggle-push" id="np" type="checkbox" aria-label="Toggle Push notifications"><label for="np">Push notifications</label></div>
<div class="row"><input data-gold="toggle-sms" id="ns" type="checkbox" aria-label="Toggle SMS notifications"><label for="ns">SMS notifications</label></div>
<div class="row"><input data-gold="toggle-digest" id="nd" type="checkbox" aria-label="Toggle Weekly digest"><label for="nd">Weekly digest</label></div>
<div class="row"><label>Digest frequency</label><select data-gold="digest-select" aria-label="Digest frequency"><option>Daily</option><option>Weekly</option><option>Monthly</option></select></div>
<div class="row"><label>Quiet hours from</label><input data-gold="quiet-start" type="text" placeholder="22:00" aria-label="Quiet hours start"><label>to</label><input data-gold="quiet-end" type="text" placeholder="07:00" aria-label="Quiet hours end"></div>
<div class="row"><input data-gold="alert-email" type="email" placeholder="Alert email address" aria-label="Alert email address"></div>
<div class="row"><button data-gold="save-btn">Save preferences</button><button data-gold="test-btn">Send test notification</button><a data-gold="back-link" href="#/profile">Back to profile settings</a></div>`),
    goals: () => [
      ['Turn on email notifications', 'click', 'toggle-email'],
      ['Switch off push notifications', 'click', 'toggle-push'],
      ['Enable SMS alerts', 'click', 'toggle-sms'],
      ['Opt in to the weekly digest', 'click', 'toggle-digest'],
      ['Change the digest frequency to "Monthly"', 'click', 'digest-select'],
      ['Save the notification preferences', 'click', 'save-btn'],
      ['Fire a test notification', 'click', 'test-btn'],
      ['Return to the profile settings page', 'click', 'back-link'],
      ['Toggle the email notifications switch', 'click', 'toggle-email'],
      ['Flip the push notifications switch', 'click', 'toggle-push'],
      ['Click the SMS notifications checkbox', 'click', 'toggle-sms'],
      ['Tick the weekly digest box', 'click', 'toggle-digest'],
      ['Pick "Daily" for the digest', 'click', 'digest-select'],
      ['Store the new notification choices', 'click', 'save-btn'],
      ['Set quiet hours to start at "23:00"', 'type', 'quiet-start', '23:00'],
      ['Set quiet hours to end at "06:30"', 'type', 'quiet-end', '06:30'],
      ['Start quiet hours at "21:00"', 'type', 'quiet-start', '21:00'],
      ['End quiet hours at "08:00"', 'type', 'quiet-end', '08:00'],
      ['Send alerts to "alerts@example.test"', 'type', 'alert-email', 'alerts@example.test'],
      ['Use "me@example.test" for alert emails', 'type', 'alert-email', 'me@example.test'],
      ['Hover over "Save preferences" to check it', 'hover', 'save-btn'],
      ['Rest the pointer on the email toggle', 'hover', 'toggle-email'],
      ['Move the mouse to "Send test notification"', 'hover', 'test-btn'],
      ['Hover on the digest frequency selector', 'hover', 'digest-select'],
      ['Float over the push toggle', 'hover', 'toggle-push'],
      ['Press Enter to save the preferences', 'press_key', 'quiet-start'],
      ['Hit Enter after setting quiet hours', 'press_key', 'quiet-end'],
      ['Press Enter to confirm the alert email', 'press_key', 'alert-email'],
      ['Tap Enter while editing quiet hours', 'press_key', 'quiet-start'],
      ['Press Escape to leave the alert email field', 'press_key', 'alert-email'],
      ['Go to the sound settings page', 'navigate', null],
      ['Open the email templates section', 'navigate', null],
      ['Visit the device management page', 'navigate', null],
      ['Scroll down to the quiet hours section', 'scroll', null],
      ['Scroll up to the notification toggles', 'scroll', null],
      ['Which notification channels are on?', 'extract', null],
      ['What are the current quiet hours?', 'extract', null],
      ['How often is the digest sent?', 'extract', null],
      ['Return to where I was before', 'back', null],
      ['Notification setup complete, done', 'done', null],
    ],
    paraphrases: {
      'Turn on email notifications': 'Activate email notifications',
      'Save the notification preferences': 'Store the notification preferences',
      'Set quiet hours to start at "{}"': 'Begin quiet hours at "{}"',
      'Hover over "{}" to check it': 'Linger over "{}" to check it',
      'Press Enter to save the preferences': 'Confirm the preference save with Enter',
    },
  },
  {
    pageKey: 'bank-app#/accounts',
    url: 'https://example.test/bank#/accounts',
    title: 'Accounts',
    slug: 'bank-accounts',
    html: page(`
<h1>My Accounts</h1>
<div class="row"><a data-gold="acct-checking" href="#/a/checking">Everyday Checking</a><span>$2,450.10</span><a data-gold="acct-savings" href="#/a/savings">High Interest Savings</a><span>$18,200.00</span><a data-gold="acct-card" href="#/a/card">Rewards Credit Card</a><span>-$340.75</span></div>
<div class="row"><button data-gold="transfer-btn">Transfer money</button><button data-gold="pay-bill-btn">Pay a bill</button><button data-gold="statement-btn">Download statement</button><a data-gold="help-link" href="#/help">Help centre</a></div>
<div class="row"><input data-gold="search-txns" type="search" placeholder="Search transactions" aria-label="Search transactions"><select data-gold="filter-select" aria-label="Filter transactions"><option>All</option><option>Income</option><option>Spending</option></select></div>
<div class="row"><input data-gold="amount-input" type="text" placeholder="Amount" aria-label="Transfer amount"><input data-gold="payee-input" type="text" placeholder="Payee name" aria-label="Payee name"><button data-gold="send-money-btn">Send money</button></div>
<div class="card"><a data-gold="txn-1" href="#/t/1">Grocery Store - $86.40</a><a data-gold="txn-2" href="#/t/2">Salary Deposit - $4,200.00</a><a data-gold="txn-3" href="#/t/3">Electricity Bill - $145.20</a></div>`),
    goals: () => [
      ['Open the "Everyday Checking" account', 'click', 'acct-checking'],
      ['View the "High Interest Savings" account', 'click', 'acct-savings'],
      ['Check the "Rewards Credit Card" balance', 'click', 'acct-card'],
      ['Start a money transfer', 'click', 'transfer-btn'],
      ['Pay a bill from this account', 'click', 'pay-bill-btn'],
      ['Get a copy of the monthly statement', 'click', 'statement-btn'],
      ['Send the money now', 'click', 'send-money-btn'],
      ['Filter transactions to "Spending" only', 'click', 'filter-select'],
      ['Look at the "Grocery Store" transaction', 'click', 'txn-1'],
      ['Open the "Salary Deposit" entry', 'click', 'txn-2'],
      ['Review the "Electricity Bill" payment', 'click', 'txn-3'],
      ['Visit the help centre', 'click', 'help-link'],
      ['Move money between my accounts', 'click', 'transfer-btn'],
      ['Fetch the statement as a file', 'click', 'statement-btn'],
      ['Search transactions for "grocery"', 'type', 'search-txns', 'grocery'],
      ['Find the "salary" transaction', 'type', 'search-txns', 'salary'],
      ['Look up "electricity" in the transactions', 'type', 'search-txns', 'electricity'],
      ['Transfer "$250.00" to someone', 'type', 'amount-input', '$250.00'],
      ['Send "$50.00" as the amount', 'type', 'amount-input', '$50.00'],
      ['Pay "City Power" as the payee', 'type', 'payee-input', 'City Power'],
      ['Hover over the "Transfer money" control', 'hover', 'transfer-btn'],
      ['Rest the pointer on the savings account', 'hover', 'acct-savings'],
      ['Move the mouse across "Pay a bill"', 'hover', 'pay-bill-btn'],
      ['Hover on the checking account link', 'hover', 'acct-checking'],
      ['Float over the "Download statement" control', 'hover', 'statement-btn'],
      ['Press Enter to search the transactions', 'press_key', 'search-txns'],
      ['Hit Enter after typing the amount', 'press_key', 'amount-input'],
      ['Press Enter to confirm the payee', 'press_key', 'payee-input'],
      ['Tap Enter to run the transaction search', 'press_key', 'search-txns'],
      ['Press Escape to clear the transaction search', 'press_key', 'search-txns'],
      ['Go to the loan applications page', 'navigate', null],
      ['Open the card controls section', 'navigate', null],
      ['Visit the branch locator page', 'navigate', null],
      ['Scroll down to the recent transactions', 'scroll', null],
      ['Scroll up to the account summary', 'scroll', null],
      ['What is the checking account balance?', 'extract', null],
      ['How much did the electricity bill cost?', 'extract', null],
      ['List the three recent transactions', 'extract', null],
      ['Go to the previous page in history', 'back', null],
      ['Banking done for today, finish', 'done', null],
    ],
    paraphrases: {
      'Open the "{}" account': 'Show the "{}" account',
      'Search transactions for "{}"': 'Hunt for the transaction "{}"',
      'Hover over the "{}" control': 'Linger over the "{}" control',
      'Press Enter to search the transactions': 'Confirm the transaction search with Enter',
      'Start a money transfer': 'Begin a money transfer',
    },
  },
  {
    pageKey: 'travel-app#/search',
    url: 'https://example.test/travel#/search',
    title: 'Flight Search',
    slug: 'travel-search',
    html: page(`
<h1>Find Flights</h1>
<div class="row"><input data-gold="from-input" type="text" placeholder="From" aria-label="Departure city"><input data-gold="to-input" type="text" placeholder="To" aria-label="Destination city"></div>
<div class="row"><input data-gold="depart-date" type="text" placeholder="Departure date" aria-label="Departure date"><input data-gold="return-date" type="text" placeholder="Return date" aria-label="Return date"><select data-gold="passengers-select" aria-label="Passengers"><option>1 passenger</option><option>2 passengers</option><option>3 passengers</option></select></div>
<div class="row"><button data-gold="search-flights">Search flights</button><input data-gold="flexible-dates" id="fd" type="checkbox" aria-label="Toggle Flexible dates"><label for="fd">Flexible dates</label></div>
<div class="row"><input data-gold="airline-a" id="aa" type="checkbox" aria-label="Toggle Qantas airline"><label for="aa">Qantas</label><input data-gold="airline-b" id="ab" type="checkbox" aria-label="Toggle Virgin airline"><label for="ab">Virgin</label><input data-gold="airline-c" id="ac" type="checkbox" aria-label="Toggle Jetstar airline"><label for="ac">Jetstar</label><select data-gold="sort-select" aria-label="Sort flights"><option>Cheapest</option><option>Fastest</option><option>Earliest</option></select></div>
<div class="card"><span>Qantas 6:00 - $189</span><button data-gold="select-1" aria-label="Select Qantas flight at 6:00">Select flight</button></div>
<div class="card"><span>Virgin 8:30 - $210</span><button data-gold="select-2" aria-label="Select Virgin flight at 8:30">Select flight</button></div>
<div class="card"><span>Jetstar 12:15 - $149</span><button data-gold="select-3" aria-label="Select Jetstar flight at 12:15">Select flight</button></div>`),
    goals: () => [
      ['Search for available flights', 'click', 'search-flights'],
      ['Pick the "Qantas" flight at 6:00', 'click', 'select-1'],
      ['Choose the "Virgin" flight at 8:30', 'click', 'select-2'],
      ['Book the "Jetstar" flight at 12:15', 'click', 'select-3'],
      ['Only show "Qantas" flights', 'click', 'airline-a'],
      ['Include "Virgin" in the results', 'click', 'airline-b'],
      ['Filter to "Jetstar" only', 'click', 'airline-c'],
      ['Allow flexible travel dates', 'click', 'flexible-dates'],
      ['Sort the flights by "Fastest"', 'click', 'sort-select'],
      ['Change the passenger count', 'click', 'passengers-select'],
      ['Run the flight search again', 'click', 'search-flights'],
      ['Select the cheapest flight option', 'click', 'select-3'],
      ['Go with the earliest departure', 'click', 'select-1'],
      ['Edit the departure city field', 'click', 'from-input'],
      ['Fly from "Melbourne"', 'type', 'from-input', 'Melbourne'],
      ['Depart from "Sydney"', 'type', 'from-input', 'Sydney'],
      ['Fly to "Brisbane"', 'type', 'to-input', 'Brisbane'],
      ['Set the destination to "Perth"', 'type', 'to-input', 'Perth'],
      ['Leave on "2026-12-20"', 'type', 'depart-date', '2026-12-20'],
      ['Return on "2026-12-27"', 'type', 'return-date', '2026-12-27'],
      ['Hover over the "Qantas" flight option', 'hover', 'select-1'],
      ['Rest the pointer below "Search flights"', 'hover', 'search-flights'],
      ['Move the mouse over the "Jetstar" flight', 'hover', 'select-3'],
      ['Hover on the sort selector', 'hover', 'sort-select'],
      ['Float over the "Virgin" flight option', 'hover', 'select-2'],
      ['Press Enter to search for flights', 'press_key', 'to-input'],
      ['Hit Enter after entering the destination', 'press_key', 'to-input'],
      ['Press Enter to confirm the departure city', 'press_key', 'from-input'],
      ['Tap Enter to run the flight search', 'press_key', 'depart-date'],
      ['Press Escape to clear the destination field', 'press_key', 'to-input'],
      ['Go to the hotel search page', 'navigate', null],
      ['Open the car rental section', 'navigate', null],
      ['Visit the travel insurance page', 'navigate', null],
      ['Scroll down to the flight results', 'scroll', null],
      ['Scroll up to the search form', 'scroll', null],
      ['What is the cheapest flight price?', 'extract', null],
      ['Which airlines fly this route?', 'extract', null],
      ['What time does the earliest flight leave?', 'extract', null],
      ['Back up one step', 'back', null],
      ['Flight picked, search complete', 'done', null],
    ],
    paraphrases: {
      'Search for available flights': 'Look for available flights',
      'Fly from "{}"': 'Depart out of "{}"',
      'Hover over the "{}" flight option': 'Linger over the "{}" flight option',
      'Press Enter to search for flights': 'Confirm the flight search with Enter',
      'Only show "{}" flights': 'Restrict results to "{}" flights',
    },
  },
  {
    pageKey: 'travel-app#/booking',
    url: 'https://example.test/travel#/booking',
    title: 'Booking',
    slug: 'travel-booking',
    html: page(`
<h1>Complete Your Booking</h1>
<h2>Choose a seat</h2>
<div class="row"><button data-gold="seat-12a" aria-label="Seat 12A">12A</button><button data-gold="seat-12b" aria-label="Seat 12B">12B</button><button data-gold="seat-12c" aria-label="Seat 12C" disabled>12C</button><button data-gold="seat-14a" aria-label="Seat 14A">14A</button><button data-gold="seat-14b" aria-label="Seat 14B">14B</button><button data-gold="seat-14c" aria-label="Seat 14C">14C</button></div>
<div class="row"><select data-gold="baggage-select" aria-label="Checked baggage"><option>No baggage</option><option>1 bag</option><option>2 bags</option></select><select data-gold="meal-select" aria-label="Meal choice"><option>No meal</option><option>Vegetarian</option><option>Gluten free</option></select></div>
<div class="row"><input data-gold="name-input" type="text" placeholder="Passenger full name" aria-label="Passenger full name"><input data-gold="passport-input" type="text" placeholder="Passport number" aria-label="Passport number"></div>
<div class="row"><textarea data-gold="requests-input" rows="2" cols="40" placeholder="Special requests" aria-label="Special requests"></textarea></div>
<div class="row"><button data-gold="confirm-btn">Confirm booking</button><a data-gold="back-results" href="#/search">Back to results</a><button data-gold="add-bag-btn">Add extra baggage</button></div>`),
    goals: () => [
      ['Choose seat "12A"', 'click', 'seat-12a'],
      ['Sit in seat "14B"', 'click', 'seat-14b'],
      ['Take the window seat "14A"', 'click', 'seat-14a'],
      ['Pick seat "12B" for this flight', 'click', 'seat-12b'],
      ['Confirm the booking now', 'click', 'confirm-btn'],
      ['Add "1 bag" of checked baggage', 'click', 'baggage-select'],
      ['Order the "Vegetarian" meal', 'click', 'meal-select'],
      ['Go back to the flight results', 'click', 'back-results'],
      ['Add more baggage to the booking', 'click', 'add-bag-btn'],
      ['Grab seat "14C"', 'click', 'seat-14c'],
      ['Select the "2 bags" baggage option', 'click', 'baggage-select'],
      ['Request the "Gluten free" meal', 'click', 'meal-select'],
      ['Lock in this booking', 'click', 'confirm-btn'],
      ['Return to the search results', 'click', 'back-results'],
      ['Enter the passenger name "Alex Morgan"', 'type', 'name-input', 'Alex Morgan'],
      ['Put "Sam Taylor" as the passenger', 'type', 'name-input', 'Sam Taylor'],
      ['Type passport number "A12345678"', 'type', 'passport-input', 'A12345678'],
      ['Enter passport "B87654321"', 'type', 'passport-input', 'B87654321'],
      ['Request "Wheelchair assistance" in special requests', 'type', 'requests-input', 'Wheelchair assistance'],
      ['Add the note "Travelling with an infant"', 'type', 'requests-input', 'Travelling with an infant'],
      ['Hover over seat "12A"', 'hover', 'seat-12a'],
      ['Rest the pointer above "Confirm booking"', 'hover', 'confirm-btn'],
      ['Move the mouse over seat "14A"', 'hover', 'seat-14a'],
      ['Hover on the baggage selector', 'hover', 'baggage-select'],
      ['Float over the meal selector', 'hover', 'meal-select'],
      ['Press Enter to confirm the passenger name', 'press_key', 'name-input'],
      ['Hit Enter after typing the passport number', 'press_key', 'passport-input'],
      ['Press Tab to move to the passport field', 'press_key', 'name-input'],
      ['Tap Enter to submit the booking form', 'press_key', 'passport-input'],
      ['Press Escape to leave the requests box', 'press_key', 'requests-input'],
      ['Go to the manage booking page', 'navigate', null],
      ['Open the fare rules page', 'navigate', null],
      ['Visit the check-in information page', 'navigate', null],
      ['Scroll down to the confirm button', 'scroll', null],
      ['Scroll up to the seat map', 'scroll', null],
      ['Which seat is currently selected?', 'extract', null],
      ['What baggage allowance is included?', 'extract', null],
      ['What is the total booking cost?', 'extract', null],
      ['Jump back to the results list', 'back', null],
      ['Booking confirmed, all set', 'done', null],
    ],
    paraphrases: {
      'Choose seat "{}"': 'Reserve seat "{}"',
      'Enter the passenger name "{}"': 'Record "{}" as the passenger name',
      'Hover over seat "{}"': 'Linger over seat "{}"',
      'Press Enter to confirm the passenger name': 'Confirm the passenger name with Enter',
      'Confirm the booking now': 'Finalise the booking now',
    },
  },
  {
    pageKey: 'music-app#/playlists',
    url: 'https://example.test/music#/playlists',
    title: 'Playlists',
    slug: 'music-playlists',
    html: page(`
<h1>My Playlists</h1>
<div class="row"><button data-gold="create-btn">Create playlist</button><input data-gold="search-music" type="search" placeholder="Search music" aria-label="Search music"><input data-gold="playlist-name" type="text" placeholder="New playlist name" aria-label="New playlist name"></div>
<div class="row"><button data-gold="shuffle-btn">Shuffle all</button><button data-gold="follow-btn">Follow artist</button></div>
<div class="card"><a data-gold="pl-1" href="#/pl/1">Morning Energy</a><button data-gold="play-1" aria-label="Play Morning Energy">Play</button><button data-gold="rename-1" aria-label="Rename Morning Energy">Rename</button><button data-gold="share-1" aria-label="Share Morning Energy">Share</button><button data-gold="delete-1" aria-label="Delete Morning Energy">Delete</button></div>
<div class="card"><a data-gold="pl-2" href="#/pl/2">Focus Beats</a><button data-gold="play-2" aria-label="Play Focus Beats">Play</button><button data-gold="rename-2" aria-label="Rename Focus Beats">Rename</button><button data-gold="share-2" aria-label="Share Focus Beats">Share</button><button data-gold="delete-2" aria-label="Delete Focus Beats">Delete</button></div>
<div class="card"><a data-gold="pl-3" href="#/pl/3">Road Trip Mix</a><button data-gold="play-3" aria-label="Play Road Trip Mix">Play</button><button data-gold="rename-3" aria-label="Rename Road Trip Mix">Rename</button><button data-gold="share-3" aria-label="Share Road Trip Mix">Share</button><button data-gold="delete-3" aria-label="Delete Road Trip Mix">Delete</button></div>
<div class="card"><span>Midnight Drive - The Wanderers</span><button data-gold="queue-1" aria-label="Add Midnight Drive to queue">Add to queue</button><span>Golden Hour - Aria Lane</span><button data-gold="queue-2" aria-label="Add Golden Hour to queue">Add to queue</button></div>`),
    goals: () => [
      ['Play the "Morning Energy" playlist', 'click', 'play-1'],
      ['Start playing "Focus Beats"', 'click', 'play-2'],
      ['Rename the "Road Trip Mix" playlist', 'click', 'rename-3'],
      ['Share "Morning Energy" with a friend', 'click', 'share-1'],
      ['Delete the "Focus Beats" playlist', 'click', 'delete-2'],
      ['Create a fresh playlist', 'click', 'create-btn'],
      ['Shuffle everything in the library', 'click', 'shuffle-btn'],
      ['Follow this artist', 'click', 'follow-btn'],
      ['Queue up "Midnight Drive"', 'click', 'queue-1'],
      ['Add "Golden Hour" to the queue', 'click', 'queue-2'],
      ['Open the "Road Trip Mix" playlist', 'click', 'pl-3'],
      ['Listen to "Morning Energy" now', 'click', 'play-1'],
      ['Send "Focus Beats" to someone', 'click', 'share-2'],
      ['Remove the "Road Trip Mix" playlist', 'click', 'delete-3'],
      ['Search music for "jazz"', 'type', 'search-music', 'jazz'],
      ['Find songs by "Aria Lane"', 'type', 'search-music', 'Aria Lane'],
      ['Look for the track "Midnight Drive"', 'type', 'search-music', 'Midnight Drive'],
      ['Name the playlist "Gym Motivation"', 'type', 'playlist-name', 'Gym Motivation'],
      ['Call the new playlist "Chill Sundays"', 'type', 'playlist-name', 'Chill Sundays'],
      ['Type "Road Anthems" as the playlist name', 'type', 'playlist-name', 'Road Anthems'],
      ['Hover over "Morning Energy" to preview it', 'hover', 'pl-1'],
      ['Rest the pointer under "Create playlist"', 'hover', 'create-btn'],
      ['Move the mouse over the play button for "Focus Beats"', 'hover', 'play-2'],
      ['Hover on "Shuffle all"', 'hover', 'shuffle-btn'],
      ['Float over the "Road Trip Mix" card', 'hover', 'pl-3'],
      ['Press Enter to search the music library', 'press_key', 'search-music'],
      ['Hit Enter to create the playlist', 'press_key', 'playlist-name'],
      ['Press Enter after naming the playlist', 'press_key', 'playlist-name'],
      ['Tap Enter to run the music search', 'press_key', 'search-music'],
      ['Press Escape to clear the music search', 'press_key', 'search-music'],
      ['Go to the liked songs page', 'navigate', null],
      ['Open the artist radio page', 'navigate', null],
      ['Visit the concert listings page', 'navigate', null],
      ['Scroll down to the track list', 'scroll', null],
      ['Scroll up to the playlist header', 'scroll', null],
      ['How many playlists are there?', 'extract', null],
      ['What tracks are in the queue?', 'extract', null],
      ['Name every playlist on this page', 'extract', null],
      ['Go back to the home screen', 'back', null],
      ['Music sorted, playback ready', 'done', null],
    ],
    paraphrases: {
      'Play the "{}" playlist': 'Start the "{}" playlist',
      'Search music for "{}"': 'Hunt for "{}" in the music library',
      'Hover over "{}" to preview it': 'Linger over "{}" for a music preview',
      'Press Enter to search the music library': 'Confirm the music search with Enter',
      'Delete the "{}" playlist': 'Remove the "{}" playlist for good',
    },
  },
  {
    pageKey: 'video-app#/watch',
    url: 'https://example.test/video#/watch',
    title: 'Watch',
    slug: 'video-watch',
    html: page(`
<h1>How Volcanoes Form</h1>
<div class="row"><button data-gold="play-btn">Play</button><button data-gold="pause-btn">Pause</button><button data-gold="fullscreen-btn">Fullscreen</button><button data-gold="mute-btn">Mute</button></div>
<div class="row"><input data-gold="seek-slider" type="range" min="0" max="100" aria-label="Seek"><input data-gold="volume-slider" type="range" min="0" max="100" aria-label="Volume"></div>
<div class="row"><button data-gold="captions-btn">Captions</button><select data-gold="quality-select" aria-label="Video quality"><option>1080p</option><option>720p</option><option>480p</option></select><select data-gold="speed-select" aria-label="Playback speed"><option>1x</option><option>1.25x</option><option>1.5x</option><option>2x</option></select></div>
<div class="row"><button data-gold="like-btn">Like</button><button data-gold="dislike-btn">Dislike</button><button data-gold="subscribe-btn">Subscribe</button><button data-gold="save-btn">Save to playlist</button></div>
<div class="row"><input data-gold="comment-input" type="text" placeholder="Add a comment" aria-label="Add a comment"><button data-gold="comment-btn">Comment</button></div>
<div class="row"><a data-gold="next-1" href="#/watch/2">Why Earthquakes Happen</a><a data-gold="next-2" href="#/watch/3">The Deep Ocean</a><input data-gold="search-videos" type="search" placeholder="Search videos" aria-label="Search videos"></div>`),
    goals: () => [
      ['Play the video', 'click', 'play-btn'],
      ['Pause the playback', 'click', 'pause-btn'],
      ['Watch in fullscreen mode', 'click', 'fullscreen-btn'],
      ['Silence the video audio', 'click', 'mute-btn'],
      ['Turn on the captions', 'click', 'captions-btn'],
      ['Set the quality to "720p"', 'click', 'quality-select'],
      ['Speed up playback to "1.5x"', 'click', 'speed-select'],
      ['Give this video a like', 'click', 'like-btn'],
      ['Subscribe to this channel', 'click', 'subscribe-btn'],
      ['Save this video to a playlist', 'click', 'save-btn'],
      ['Post the comment', 'click', 'comment-btn'],
      ['Watch "Why Earthquakes Happen" next', 'click', 'next-1'],
      ['Jump to "The Deep Ocean" video', 'click', 'next-2'],
      ['Drag the seek bar to the middle', 'click', 'seek-slider'],
      ['Write "Great explanation!" as a comment', 'type', 'comment-input', 'Great explanation!'],
      ['Comment "Loved the visuals" on this video', 'type', 'comment-input', 'Loved the visuals'],
      ['Search videos for "volcanoes"', 'type', 'search-videos', 'volcanoes'],
      ['Find videos about "oceans"', 'type', 'search-videos', 'oceans'],
      ['Look up "earthquakes" videos', 'type', 'search-videos', 'earthquakes'],
      ['Type "Thanks for sharing" in the comment box', 'type', 'comment-input', 'Thanks for sharing'],
      ['Hover over "Play" to see the tooltip', 'hover', 'play-btn'],
      ['Rest the pointer next to "Subscribe"', 'hover', 'subscribe-btn'],
      ['Move the mouse over the volume slider', 'hover', 'volume-slider'],
      ['Hover on the captions button', 'hover', 'captions-btn'],
      ['Float above "Like"', 'hover', 'like-btn'],
      ['Press Space to pause the video', 'press_key', 'play-btn'],
      ['Press F for fullscreen', 'press_key', 'fullscreen-btn'],
      ['Press M to mute the sound', 'press_key', 'mute-btn'],
      ['Press Enter to post the comment', 'press_key', 'comment-input'],
      ['Press Enter to search the videos', 'press_key', 'search-videos'],
      ['Go to the channel page', 'navigate', null],
      ['Open the trending videos page', 'navigate', null],
      ['Visit the subscriptions feed', 'navigate', null],
      ['Scroll down to the comments section', 'scroll', null],
      ['Scroll up to the video player', 'scroll', null],
      ['How long is this video?', 'extract', null],
      ['What is the title of this video?', 'extract', null],
      ['How many likes does it have?', 'extract', null],
      ['Return to the video list', 'back', null],
      ['Video watched, closing time', 'done', null],
    ],
    paraphrases: {
      'Play the video': 'Start the video playing',
      'Turn on the captions': 'Enable the captions',
      'Search videos for "{}"': 'Hunt for videos about "{}"',
      'Hover over "{}" to see the tooltip': 'Linger over "{}" to see the tooltip',
      'Press Space to pause the video': 'Use the Space bar to pause the video',
    },
  },
  {
    pageKey: 'social-app#/feed',
    url: 'https://example.test/social#/feed',
    title: 'Feed',
    slug: 'social-feed',
    html: page(`
<h1>Your Feed</h1>
<div class="row"><textarea data-gold="post-box" rows="2" cols="40" placeholder="Share an update" aria-label="Share an update"></textarea><button data-gold="post-btn">Post</button></div>
<div class="row"><input data-gold="search-people" type="search" placeholder="Search people" aria-label="Search people"><button data-gold="tab-foryou">For You</button><button data-gold="tab-following">Following</button></div>
<div class="card"><span>Priya: Just finished a marathon!</span><button data-gold="like-1" aria-label="Like Priya marathon post">Like</button><button data-gold="comment-1" aria-label="Comment on Priya marathon post">Comment</button><button data-gold="share-1" aria-label="Share Priya marathon post">Share</button><button data-gold="save-1" aria-label="Save Priya marathon post">Save</button><input data-gold="reply-1" type="text" placeholder="Reply to Priya" aria-label="Reply to Priya"></div>
<div class="card"><span>Sam: New puppy photos</span><button data-gold="like-2" aria-label="Like Sam puppy post">Like</button><button data-gold="comment-2" aria-label="Comment on Sam puppy post">Comment</button><button data-gold="share-2" aria-label="Share Sam puppy post">Share</button><button data-gold="save-2" aria-label="Save Sam puppy post">Save</button></div>
<div class="card"><span>Lee: Gardening tips for winter</span><button data-gold="like-3" aria-label="Like Lee gardening post">Like</button><button data-gold="comment-3" aria-label="Comment on Lee gardening post">Comment</button><button data-gold="share-3" aria-label="Share Lee gardening post">Share</button><button data-gold="save-3" aria-label="Save Lee gardening post">Save</button></div>
<div class="row"><button data-gold="follow-priya">Follow Priya</button><button data-gold="follow-sam">Follow Sam</button></div>`),
    goals: () => [
      ['Like the marathon post', 'click', 'like-1'],
      ['Like the puppy photos post', 'click', 'like-2'],
      ['Comment on the gardening post', 'click', 'comment-3'],
      ['Share the marathon post', 'click', 'share-1'],
      ['Save the puppy post for later', 'click', 'save-2'],
      ['Publish the update', 'click', 'post-btn'],
      ['Follow "Priya"', 'click', 'follow-priya'],
      ['Follow "Sam"', 'click', 'follow-sam'],
      ['Switch to the "Following" feed', 'click', 'tab-following'],
      ['Switch to the "For You" feed', 'click', 'tab-foryou'],
      ['Bookmark the gardening post', 'click', 'save-3'],
      ['Repost the puppy photos', 'click', 'share-2'],
      ['Open the comments on the marathon post', 'click', 'comment-1'],
      ['Heart the gardening tips post', 'click', 'like-3'],
      ['Write "Hello everyone!" as an update', 'type', 'post-box', 'Hello everyone!'],
      ['Post "Great morning for a run"', 'type', 'post-box', 'Great morning for a run'],
      ['Reply "Congrats!" to Priya', 'type', 'reply-1', 'Congrats!'],
      ['Reply "So cute!" to the puppy post', 'type', 'reply-1', 'So cute!'],
      ['Search for the person "Priya"', 'type', 'search-people', 'Priya'],
      ['Find "Sam" in the people search', 'type', 'search-people', 'Sam'],
      ['Hover over the marathon post like button', 'hover', 'like-1'],
      ['Rest the pointer by "Post"', 'hover', 'post-btn'],
      ['Move the mouse towards "Follow Priya"', 'hover', 'follow-priya'],
      ['Hover on the share button for the puppy post', 'hover', 'share-2'],
      ['Float over the gardening post', 'hover', 'like-3'],
      ['Press Ctrl and Enter together to publish', 'press_key', 'post-box'],
      ['Press Enter to send the reply', 'press_key', 'reply-1'],
      ['Hit Enter after typing a reply', 'press_key', 'reply-1'],
      ['Press Enter to search for people', 'press_key', 'search-people'],
      ['Press Escape to clear the people search', 'press_key', 'search-people'],
      ['Go to the messages inbox', 'navigate', null],
      ['Open the groups directory', 'navigate', null],
      ['Visit the events calendar page', 'navigate', null],
      ['Scroll down to load older posts', 'scroll', null],
      ['Scroll up to the compose box', 'scroll', null],
      ['Who posted most recently?', 'extract', null],
      ['How many posts are visible?', 'extract', null],
      ['What did Priya post about?', 'extract', null],
      ['Go back to the main feed', 'back', null],
      ['Caught up on the feed, done', 'done', null],
    ],
    paraphrases: {
      'Like the marathon post': 'Appreciate the marathon post',
      'Publish the update': 'Share the update now',
      'Search for the person "{}"': 'Look for the person "{}"',
      'Hover over the marathon post like button': 'Linger over the marathon post like button',
      'Press Enter to send the reply': 'Confirm the reply with Enter',
    },
  },
  {
    pageKey: 'social-app#/profile',
    url: 'https://example.test/social#/profile',
    title: 'Profile',
    slug: 'social-profile',
    html: page(`
<h1>Priya Sharma</h1>
<div class="row"><span>Runner and photographer</span><a data-gold="website-link" href="#/site">priyasharma.example.test</a></div>
<div class="row"><button data-gold="follow-btn">Follow</button><button data-gold="message-btn">Message</button><button data-gold="edit-btn">Edit profile</button><button data-gold="block-btn">Block</button><a data-gold="report-link" href="#/report">Report</a></div>
<div class="row"><button data-gold="tab-posts">Posts</button><button data-gold="tab-photos">Photos</button><button data-gold="tab-about">About</button></div>
<div class="row"><input data-gold="search-profile" type="search" placeholder="Search this profile" aria-label="Search this profile"><textarea data-gold="wall-input" rows="2" cols="30" placeholder="Write on the wall" aria-label="Write on the wall"></textarea><button data-gold="wall-btn">Post to wall</button></div>
<div class="row"><a data-gold="photo-1" href="#/photo/1">Marathon finish line</a><a data-gold="photo-2" href="#/photo/2">Sunset run</a><a data-gold="photo-3" href="#/photo/3">Trail shoes</a><a data-gold="photo-4" href="#/photo/4">Race medal</a></div>`),
    goals: () => [
      ['Follow this person', 'click', 'follow-btn'],
      ['Send Priya a direct message', 'click', 'message-btn'],
      ['Edit the profile details', 'click', 'edit-btn'],
      ['Block this account', 'click', 'block-btn'],
      ['Report this profile', 'click', 'report-link'],
      ['View the photos tab', 'click', 'tab-photos'],
      ['Read the about section', 'click', 'tab-about'],
      ['See the posts tab', 'click', 'tab-posts'],
      ['Open the photo "Marathon finish line"', 'click', 'photo-1'],
      ['Look at the "Sunset run" photo', 'click', 'photo-2'],
      ['Open the "Race medal" picture', 'click', 'photo-4'],
      ['Visit the linked website', 'click', 'website-link'],
      ['Post the wall message', 'click', 'wall-btn'],
      ['Check the "Trail shoes" photo', 'click', 'photo-3'],
      ['Search this profile for "marathon"', 'type', 'search-profile', 'marathon'],
      ['Find "race" on this profile', 'type', 'search-profile', 'race'],
      ['Write "Great photos!" on the wall', 'type', 'wall-input', 'Great photos!'],
      ['Leave "Inspiring runs!" on the wall', 'type', 'wall-input', 'Inspiring runs!'],
      ['Search the profile for "trail"', 'type', 'search-profile', 'trail'],
      ['Post "Well done!" to the wall', 'type', 'wall-input', 'Well done!'],
      ['Hover over the "Follow" button', 'hover', 'follow-btn'],
      ['Rest the pointer beneath "Message"', 'hover', 'message-btn'],
      ['Move the mouse over the "Marathon finish line" photo', 'hover', 'photo-1'],
      ['Hover on the photos tab', 'hover', 'tab-photos'],
      ['Float above the "Block" button', 'hover', 'block-btn'],
      ['Press Enter to search the profile', 'press_key', 'search-profile'],
      ['Hit Enter to post to the wall', 'press_key', 'wall-input'],
      ['Press Enter after writing on the wall', 'press_key', 'wall-input'],
      ['Tap Enter to run the profile search', 'press_key', 'search-profile'],
      ['Press Escape to clear the profile search', 'press_key', 'search-profile'],
      ['Go to the followers list page', 'navigate', null],
      ['Open the mutual friends page', 'navigate', null],
      ['Visit the profile privacy page', 'navigate', null],
      ['Scroll down to the older photos', 'scroll', null],
      ['Scroll up to the profile header', 'scroll', null],
      ['What does the bio say?', 'extract', null],
      ['How many followers does Priya have?', 'extract', null],
      ['List the photo captions', 'extract', null],
      ['Head back to the feed', 'back', null],
      ['Profile visit finished, done', 'done', null],
    ],
    paraphrases: {
      'Follow this person': 'Start following this person',
      'Search this profile for "{}"': 'Hunt through this profile for "{}"',
      'Hover over the "{}" button': 'Linger over the "{}" button',
      'Press Enter to search the profile': 'Confirm the profile search with Enter',
      'Open the photo "{}"': 'View the photo "{}"',
    },
  },
  {
    pageKey: 'news-app#/home',
    url: 'https://example.test/news#/home',
    title: 'News',
    slug: 'news-home',
    html: page(`
<h1>Daily Headlines</h1>
<div class="row"><a data-gold="sec-world" href="#/world">World</a><a data-gold="sec-tech" href="#/tech">Technology</a><a data-gold="sec-sport" href="#/sport">Sport</a><a data-gold="sec-culture" href="#/culture">Culture</a><select data-gold="edition-select" aria-label="Edition"><option>Morning</option><option>Evening</option><option>Weekend</option></select></div>
<div class="row"><input data-gold="search-news" type="search" placeholder="Search news" aria-label="Search news"><button data-gold="search-button">Search</button></div>
<div class="card"><a data-gold="art-1" href="#/a/1">City unveils new tram network</a><button data-gold="bm-1" aria-label="Bookmark City unveils new tram network">Bookmark</button></div>
<div class="card"><a data-gold="art-2" href="#/a/2">Local team wins the grand final</a><button data-gold="bm-2" aria-label="Bookmark Local team wins the grand final">Bookmark</button></div>
<div class="card"><a data-gold="art-3" href="#/a/3">New telescope spots distant planet</a><button data-gold="bm-3" aria-label="Bookmark New telescope spots distant planet">Bookmark</button></div>
<div class="card"><a data-gold="art-4" href="#/a/4">Festival draws record crowds</a><button data-gold="bm-4" aria-label="Bookmark Festival draws record crowds">Bookmark</button></div>
<div class="row"><input data-gold="newsletter-email" type="email" placeholder="Email for newsletter" aria-label="Email for newsletter"><button data-gold="subscribe-btn">Subscribe</button><a data-gold="weather-link" href="#/weather">Weather</a></div>`),
    goals: () => [
      ['Read the story "City unveils new tram network"', 'click', 'art-1'],
      ['Open the article "Local team wins the grand final"', 'click', 'art-2'],
      ['Read about the "New telescope spots distant planet" story', 'click', 'art-3'],
      ['Bookmark the tram network story', 'click', 'bm-1'],
      ['Save the grand final article', 'click', 'bm-2'],
      ['Bookmark the telescope story', 'click', 'bm-3'],
      ['Browse the "Technology" section', 'click', 'sec-tech'],
      ['Go to the "Sport" section', 'click', 'sec-sport'],
      ['Check the "Culture" pages', 'click', 'sec-culture'],
      ['Switch to the "Evening" edition', 'click', 'edition-select'],
      ['Sign up for the newsletter', 'click', 'subscribe-btn'],
      ['Check the weather forecast', 'click', 'weather-link'],
      ['Search the news archive', 'click', 'search-button'],
      ['Open the "World" news section', 'click', 'sec-world'],
      ['Search news for "tram"', 'type', 'search-news', 'tram'],
      ['Find stories about "telescope"', 'type', 'search-news', 'telescope'],
      ['Look for "festival" coverage', 'type', 'search-news', 'festival'],
      ['Subscribe with "reader@example.test"', 'type', 'newsletter-email', 'reader@example.test'],
      ['Sign up "newsfan@example.test" for the newsletter', 'type', 'newsletter-email', 'newsfan@example.test'],
      ['Enter "morning@example.test" for the digest', 'type', 'newsletter-email', 'morning@example.test'],
      ['Hover over the tram story headline', 'hover', 'art-1'],
      ['Rest the pointer alongside "Subscribe"', 'hover', 'subscribe-btn'],
      ['Move the mouse across the "Technology" link', 'hover', 'sec-tech'],
      ['Hover on the bookmark for the telescope story', 'hover', 'bm-3'],
      ['Float over the grand final headline', 'hover', 'art-2'],
      ['Press Enter to search the news', 'press_key', 'search-news'],
      ['Hit Enter to subscribe to the newsletter', 'press_key', 'newsletter-email'],
      ['Press Enter after typing a news query', 'press_key', 'search-news'],
      ['Tap Enter to run the news search', 'press_key', 'search-news'],
      ['Press Escape to clear the news search', 'press_key', 'search-news'],
      ['Go to the opinion pages', 'navigate', null],
      ['Open the crosswords section', 'navigate', null],
      ['Visit the archive from last year', 'navigate', null],
      ['Scroll down to the older headlines', 'scroll', null],
      ['Scroll up to the top stories', 'scroll', null],
      ['What are the four headlines?', 'extract', null],
      ['Which section has the most stories?', 'extract', null],
      ['What is the lead story today?', 'extract', null],
      ['Go back to the front page', 'back', null],
      ['News read, signing off', 'done', null],
    ],
    paraphrases: {
      'Read the story "{}"': 'Open the story "{}" to read it',
      'Search news for "{}"': 'Hunt for news about "{}"',
      'Hover over the tram story headline': 'Linger over the tram story headline',
      'Press Enter to search the news': 'Confirm the news search with Enter',
      'Browse the "{}" section': 'Explore the "{}" section',
    },
  },
  {
    pageKey: 'recipes-app#/browse',
    url: 'https://example.test/recipes#/browse',
    title: 'Recipes',
    slug: 'recipes-browse',
    html: page(`
<h1>Browse Recipes</h1>
<div class="row"><input data-gold="search-recipes" type="search" placeholder="Search recipes" aria-label="Search recipes"><button data-gold="search-button">Search</button><select data-gold="sort-select" aria-label="Sort recipes"><option>Popular</option><option>Quickest</option><option>Newest</option></select></div>
<div class="row"><button data-gold="cuisine-italian">Italian</button><button data-gold="cuisine-thai">Thai</button><button data-gold="cuisine-mexican">Mexican</button><select data-gold="time-select" aria-label="Maximum cook time"><option>Under 30 min</option><option>Under 60 min</option><option>Any time</option></select></div>
<div class="card"><a data-gold="recipe-1" href="#/r/1">Creamy Garlic Pasta</a><span>25 min</span><button data-gold="view-1" aria-label="View Creamy Garlic Pasta recipe">View recipe</button><button data-gold="save-1" aria-label="Save Creamy Garlic Pasta">Save</button></div>
<div class="card"><a data-gold="recipe-2" href="#/r/2">Green Curry</a><span>40 min</span><button data-gold="view-2" aria-label="View Green Curry recipe">View recipe</button><button data-gold="save-2" aria-label="Save Green Curry">Save</button></div>
<div class="card"><a data-gold="recipe-3" href="#/r/3">Fish Tacos</a><span>20 min</span><button data-gold="view-3" aria-label="View Fish Tacos recipe">View recipe</button><button data-gold="save-3" aria-label="Save Fish Tacos">Save</button></div>
<div class="row"><label>Servings</label><button data-gold="serv-minus">Less</button><input data-gold="serv-input" type="text" placeholder="4" aria-label="Servings" value="4"><button data-gold="serv-plus">More</button><button data-gold="shopping-btn">Shopping list</button></div>`),
    goals: () => [
      ['View the "Creamy Garlic Pasta" recipe', 'click', 'view-1'],
      ['Open the "Green Curry" recipe', 'click', 'view-2'],
      ['See how to make "Fish Tacos"', 'click', 'view-3'],
      ['Save "Creamy Garlic Pasta" to my collection', 'click', 'save-1'],
      ['Keep the "Green Curry" recipe', 'click', 'save-2'],
      ['Show only "Italian" recipes', 'click', 'cuisine-italian'],
      ['Filter to "Thai" cooking', 'click', 'cuisine-thai'],
      ['Browse the "Mexican" dishes', 'click', 'cuisine-mexican'],
      ['Sort recipes by "Quickest"', 'click', 'sort-select'],
      ['Limit cooking time to "Under 30 min"', 'click', 'time-select'],
      ['Add one more serving', 'click', 'serv-plus'],
      ['Drop the servings down by one', 'click', 'serv-minus'],
      ['Build a shopping list from this page', 'click', 'shopping-btn'],
      ['Search the recipe collection', 'click', 'search-button'],
      ['Search recipes for "pasta"', 'type', 'search-recipes', 'pasta'],
      ['Find a "curry" recipe', 'type', 'search-recipes', 'curry'],
      ['Look for "tacos" recipes', 'type', 'search-recipes', 'tacos'],
      ['Cook for "6" people', 'type', 'serv-input', '6'],
      ['Set servings to "2"', 'type', 'serv-input', '2'],
      ['Make enough for "8" servings', 'type', 'serv-input', '8'],
      ['Hover over "Creamy Garlic Pasta"', 'hover', 'recipe-1'],
      ['Rest the pointer on the "Green Curry" card', 'hover', 'recipe-2'],
      ['Move the mouse onto "Fish Tacos"', 'hover', 'recipe-3'],
      ['Hover on the save button for the pasta', 'hover', 'save-1'],
      ['Float beside "Shopping list"', 'hover', 'shopping-btn'],
      ['Press Enter to search the recipes', 'press_key', 'search-recipes'],
      ['Hit Enter after setting the servings', 'press_key', 'serv-input'],
      ['Press Enter to confirm the serving count', 'press_key', 'serv-input'],
      ['Tap Enter to run the recipe search', 'press_key', 'search-recipes'],
      ['Press Escape to clear the recipe search', 'press_key', 'search-recipes'],
      ['Go to the meal planner page', 'navigate', null],
      ['Open the pantry inventory section', 'navigate', null],
      ['Visit the cooking tips library', 'navigate', null],
      ['Scroll down to the dessert recipes', 'scroll', null],
      ['Scroll up to the cuisine filters', 'scroll', null],
      ['How long does the pasta take?', 'extract', null],
      ['Which recipes are under 30 minutes?', 'extract', null],
      ['List all three recipe names', 'extract', null],
      ['Return to the recipe index', 'back', null],
      ['Dinner decided, kitchen time', 'done', null],
    ],
    paraphrases: {
      'View the "{}" recipe': 'Show the "{}" recipe',
      'Search recipes for "{}"': 'Hunt for a "{}" recipe',
      'Hover over "{}"': 'Linger over "{}"',
      'Press Enter to search the recipes': 'Confirm the recipe search with Enter',
      'Show only "{}" recipes': 'Restrict the list to "{}" recipes',
    },
  },
  {
    pageKey: 'fitness-app#/workouts',
    url: 'https://example.test/fitness#/workouts',
    title: 'Workouts',
    slug: 'fitness-workouts',
    html: page(`
<h1>Workouts</h1>
<div class="row"><button data-gold="filter-strength">Strength</button><button data-gold="filter-cardio">Cardio</button><button data-gold="filter-flex">Flexibility</button><button data-gold="timer-btn">Start rest timer</button><a data-gold="history-link" href="#/history">Workout history</a></div>
<div class="card"><a data-gold="workout-1" href="#/w/1">Full Body Blast</a><span>45 min</span><button data-gold="start-1" aria-label="Start Full Body Blast">Start workout</button><a data-gold="details-1" href="#/w/1/details" aria-label="Details for Full Body Blast">Details</a></div>
<div class="card"><a data-gold="workout-2" href="#/w/2">Morning Run</a><span>30 min</span><button data-gold="start-2" aria-label="Start Morning Run">Start workout</button><a data-gold="details-2" href="#/w/2/details" aria-label="Details for Morning Run">Details</a></div>
<div class="card"><a data-gold="workout-3" href="#/w/3">Evening Yoga</a><span>60 min</span><button data-gold="start-3" aria-label="Start Evening Yoga">Start workout</button><a data-gold="details-3" href="#/w/3/details" aria-label="Details for Evening Yoga">Details</a></div>
<div class="row"><select data-gold="exercise-select" aria-label="Exercise"><option>Squat</option><option>Bench Press</option><option>Deadlift</option></select><input data-gold="sets-input" type="text" placeholder="Sets" aria-label="Sets"><input data-gold="reps-input" type="text" placeholder="Reps" aria-label="Reps"><button data-gold="log-btn">Log set</button></div>
<div class="row"><input data-gold="goal-input" type="text" placeholder="Weekly goal" aria-label="Weekly goal"><button data-gold="goal-btn">Save goal</button></div>`),
    goals: () => [
      ['Begin the "Full Body Blast" workout', 'click', 'start-1'],
      ['Kick off the "Morning Run"', 'click', 'start-2'],
      ['Start the "Evening Yoga" session', 'click', 'start-3'],
      ['See the details for "Full Body Blast"', 'click', 'details-1'],
      ['Record a completed set', 'click', 'log-btn'],
      ['Store the weekly goal', 'click', 'goal-btn'],
      ['Begin the rest timer', 'click', 'timer-btn'],
      ['Review past workout sessions', 'click', 'history-link'],
      ['Narrow to "Strength" workouts', 'click', 'filter-strength'],
      ['Show "Cardio" workouts only', 'click', 'filter-cardio'],
      ['Browse "Flexibility" routines', 'click', 'filter-flex'],
      ['Choose "Deadlift" as the exercise', 'click', 'exercise-select'],
      ['Open the "Morning Run" workout page', 'click', 'workout-2'],
      ['Launch "Evening Yoga" now', 'click', 'start-3'],
      ['Log "4" sets', 'type', 'sets-input', '4'],
      ['Record "12" reps', 'type', 'reps-input', '12'],
      ['Enter "3" for the sets', 'type', 'sets-input', '3'],
      ['Put "10" as the rep count', 'type', 'reps-input', '10'],
      ['Aim for "5" workouts this week', 'type', 'goal-input', '5'],
      ['Set the weekly goal to "3 sessions"', 'type', 'goal-input', '3 sessions'],
      ['Pause the pointer over "Start workout" for Full Body Blast', 'hover', 'start-1'],
      ['Hold the cursor over the rest timer button', 'hover', 'timer-btn'],
      ['Glide the mouse over "Morning Run"', 'hover', 'workout-2'],
      ['Dwell on the "Evening Yoga" card', 'hover', 'workout-3'],
      ['Keep the pointer over "Log set"', 'hover', 'log-btn'],
      ['Press Enter to log the set', 'press_key', 'reps-input'],
      ['Hit Enter after entering the reps', 'press_key', 'reps-input'],
      ['Press Enter to save the weekly goal', 'press_key', 'goal-input'],
      ['Tap Enter to record the set', 'press_key', 'sets-input'],
      ['Press Escape to clear the reps field', 'press_key', 'reps-input'],
      ['Go to the nutrition tracker page', 'navigate', null],
      ['Open the personal records section', 'navigate', null],
      ['Visit the trainer directory page', 'navigate', null],
      ['Scroll down to the logging form', 'scroll', null],
      ['Scroll up to the workout cards', 'scroll', null],
      ['How long is the Full Body Blast?', 'extract', null],
      ['Which workouts are cardio?', 'extract', null],
      ['What is the current weekly goal?', 'extract', null],
      ['Return to the dashboard', 'back', null],
      ['Workout logged, session over', 'done', null],
    ],
    paraphrases: {
      'Begin the "{}" workout': 'Commence the "{}" workout',
      'Log "{}" sets': 'Register "{}" sets',
      'Press Enter to log the set': 'Confirm the set log with Enter',
      'Narrow to "{}" workouts': 'Confine the list to "{}" workouts',
      'Pause the pointer over "{}" for Full Body Blast': 'Hold the pointer over "{}" for Full Body Blast',
    },
  },
  {
    pageKey: 'learn-app#/courses',
    url: 'https://example.test/learn#/courses',
    title: 'Courses',
    slug: 'learn-courses',
    html: page(`
<h1>My Courses</h1>
<div class="row"><input data-gold="search-courses" type="search" placeholder="Search courses" aria-label="Search courses"><button data-gold="search-button">Search</button><select data-gold="status-select" aria-label="Filter by status"><option>In progress</option><option>Completed</option><option>Not started</option></select></div>
<div class="row"><button data-gold="cat-code">Coding</button><button data-gold="cat-design">Design</button><button data-gold="cat-language">Languages</button></div>
<div class="card"><a data-gold="course-1" href="#/c/1">Python Basics</a><span>62% complete</span><button data-gold="resume-1" aria-label="Resume Python Basics">Resume</button><a data-gold="syllabus-1" href="#/c/1/syllabus" aria-label="Syllabus for Python Basics">Syllabus</a></div>
<div class="card"><a data-gold="course-2" href="#/c/2">UI Design Foundations</a><span>Not started</span><button data-gold="enroll-2" aria-label="Enroll in UI Design Foundations">Enroll</button><a data-gold="syllabus-2" href="#/c/2/syllabus" aria-label="Syllabus for UI Design Foundations">Syllabus</a></div>
<div class="card"><a data-gold="course-3" href="#/c/3">Spanish for Travel</a><span>100% complete</span><button data-gold="cert-3" aria-label="Download certificate for Spanish for Travel">Certificate</button><button data-gold="quiz-3" aria-label="Retake Spanish for Travel quiz">Retake quiz</button></div>
<div class="row"><a data-gold="lesson-1" href="#/c/1/lesson/5">Lesson 5: Loops</a><a data-gold="lesson-2" href="#/c/1/lesson/6">Lesson 6: Functions</a><textarea data-gold="notes-input" rows="2" cols="30" placeholder="Course notes" aria-label="Course notes"></textarea></div>`),
    goals: () => [
      ['Resume the "Python Basics" course', 'click', 'resume-1'],
      ['Enroll in "UI Design Foundations"', 'click', 'enroll-2'],
      ['Download the "Spanish for Travel" certificate', 'click', 'cert-3'],
      ['Retake the Spanish quiz', 'click', 'quiz-3'],
      ['View the syllabus for "Python Basics"', 'click', 'syllabus-1'],
      ['Check the "UI Design Foundations" syllabus', 'click', 'syllabus-2'],
      ['Continue with "Lesson 5: Loops"', 'click', 'lesson-1'],
      ['Jump into "Lesson 6: Functions"', 'click', 'lesson-2'],
      ['Show "Coding" courses only', 'click', 'cat-code'],
      ['Browse the "Design" courses', 'click', 'cat-design'],
      ['Explore "Languages" courses', 'click', 'cat-language'],
      ['Filter to "Completed" courses', 'click', 'status-select'],
      ['Open the "Python Basics" course page', 'click', 'course-1'],
      ['Search the course catalogue', 'click', 'search-button'],
      ['Search courses for "python"', 'type', 'search-courses', 'python'],
      ['Find a course about "design"', 'type', 'search-courses', 'design'],
      ['Look for "spanish" courses', 'type', 'search-courses', 'spanish'],
      ['Note "Review loops before Friday" in the course notes', 'type', 'notes-input', 'Review loops before Friday'],
      ['Write "Quiz on Monday" in the notes', 'type', 'notes-input', 'Quiz on Monday'],
      ['Jot down "Ask about decorators" in the notes', 'type', 'notes-input', 'Ask about decorators'],
      ['Pause the pointer over "Resume"', 'hover', 'resume-1'],
      ['Hold the cursor over "Enroll"', 'hover', 'enroll-2'],
      ['Glide the mouse across "Spanish for Travel"', 'hover', 'course-3'],
      ['Dwell on the certificate button', 'hover', 'cert-3'],
      ['Keep the pointer over the search box', 'hover', 'search-courses'],
      ['Press Enter to search the courses', 'press_key', 'search-courses'],
      ['Hit Enter after typing a course name', 'press_key', 'search-courses'],
      ['Press Enter to save the course note', 'press_key', 'notes-input'],
      ['Tap Enter to run the course search', 'press_key', 'search-courses'],
      ['Press Escape to clear the course search', 'press_key', 'search-courses'],
      ['Go to the achievements page', 'navigate', null],
      ['Open the learning paths section', 'navigate', null],
      ['Visit the tutor booking page', 'navigate', null],
      ['Scroll down to the completed courses', 'scroll', null],
      ['Scroll up to the course filters', 'scroll', null],
      ['How far through Python Basics am I?', 'extract', null],
      ['Which courses are completed?', 'extract', null],
      ['What is the next lesson in Python Basics?', 'extract', null],
      ['Return to the course catalogue', 'back', null],
      ['Study session over, logging off', 'done', null],
    ],
    paraphrases: {
      'Resume the "{}" course': 'Pick up the "{}" course',
      'Search courses for "{}"': 'Hunt for a "{}" course',
      'Press Enter to search the courses': 'Confirm the course search with Enter',
      'Show "{}" courses only': 'Restrict courses to "{}" only',
      'Pause the pointer over "{}"': 'Hold the pointer over "{}"',
    },
  },
];

const ACTIONS9 = ['navigate', 'press_key', 'click', 'hover', 'type', 'scroll', 'extract', 'back', 'done'];
const TARGET_ACTIONS = new Set(['click', 'type', 'hover', 'press_key']);

function fail(msg) {
  console.error('GENERATOR FAIL: ' + msg);
  process.exit(1);
}

function slots(template) {
  return (template.match(/\{\}/g) || []).length;
}

// Static validation of the page catalog: template uniqueness across pages
// (real + paraphrase templates), paraphrase key/slot validity, goal hygiene.
function validateCatalog() {
  const templateOwner = new Map();
  const register = (template, where) => {
    const prev = templateOwner.get(template);
    if (prev && prev !== where) {
      fail(`template collision: ${JSON.stringify(template)} used by ${prev} and ${where}`);
    }
    templateOwner.set(template, where);
  };
  for (const def of PAGE_DEFS) {
    const goals = def.goals();
    const seenGoals = new Set();
    const actions = new Set();
    for (const [goal, action, goldKey, goldText] of goals) {
      if (typeof goal !== 'string' || goal.length === 0) fail(`${def.pageKey}: empty goal`);
      if (goal.includes("'")) fail(`${def.pageKey}: goal contains a single quote: ${JSON.stringify(goal)}`);
      if (seenGoals.has(goal)) fail(`${def.pageKey}: duplicate goal: ${JSON.stringify(goal)}`);
      seenGoals.add(goal);
      if (!ACTIONS9.includes(action)) fail(`${def.pageKey}: bad action ${action}`);
      actions.add(action);
      const isTarget = TARGET_ACTIONS.has(action);
      if (isTarget && !goldKey) fail(`${def.pageKey}: target action without goldKey: ${JSON.stringify(goal)}`);
      if (!isTarget && goldKey) fail(`${def.pageKey}: no-target action with goldKey: ${JSON.stringify(goal)}`);
      if (action === 'type' && (goldText === undefined || goldText === null)) {
        fail(`${def.pageKey}: type goal without gold_text: ${JSON.stringify(goal)}`);
      }
      if (action !== 'type' && goldText) fail(`${def.pageKey}: non-type goal with gold_text: ${JSON.stringify(goal)}`);
      register(templateOf(goal), def.pageKey);
    }
    const missing = ACTIONS9.filter((a) => !actions.has(a));
    if (missing.length) fail(`${def.pageKey}: missing actions ${missing.join(',')}`);
    for (const [base, para] of Object.entries(def.paraphrases || {})) {
      if (!goals.some(([g]) => templateOf(g) === base)) {
        fail(`${def.pageKey}: paraphrase key matches no goal template: ${JSON.stringify(base)}`);
      }
      if (slots(base) !== slots(para)) {
        fail(`${def.pageKey}: paraphrase slot mismatch: ${JSON.stringify(base)} -> ${JSON.stringify(para)}`);
      }
      register(para, def.pageKey + ' (paraphrase)');
    }
  }
  return templateOwner.size;
}

async function main() {
  const args = process.argv.slice(2);
  let seed = SEED;
  let out = null;
  for (let i = 0; i < args.length; i++) {
    if (args[i] === '--seed') seed = Number(args[++i]);
    else if (args[i] === '--out') out = args[++i];
    else fail('unknown arg: ' + args[i]);
  }
  if (!Number.isInteger(seed)) fail('--seed must be an integer');
  const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
  const outPath = out ? path.resolve(out) : path.join(root, 'data', 'dataset.jsonl');
  fs.mkdirSync(path.dirname(outPath), { recursive: true });

  const templateCount = validateCatalog();

  const browser = await chromium.launch();
  const rows = [];
  try {
    for (const def of PAGE_DEFS) {
      const page = await browser.newPage({ viewport: { width: 1280, height: 720 } });
      await page.setContent(def.html, { waitUntil: 'domcontentloaded' });
      await page.waitForTimeout(50);
      const snap = await extractPlaywrightSnapshot(page);
      const goldMap = await page.evaluate(() => {
        const m = {};
        document.querySelectorAll('[data-gold]').forEach((el) => {
          m[el.getAttribute('data-gold')] = el.getAttribute('data-kevin-id');
        });
        return m;
      });
      await page.close();
      const elements = snap.elements || [];
      if (elements.length < 2) fail(`${def.pageKey}: only ${elements.length} elements extracted`);
      const seenTexts = new Map();
      for (const el of elements) {
        const ct = candidateTextOf(el);
        if (!ct) fail(`${def.pageKey}: element ${el.id} has empty candidateText`);
        if (seenTexts.has(ct)) {
          fail(`${def.pageKey}: duplicate candidateText ${JSON.stringify(ct)} on ${seenTexts.get(ct)} and ${el.id}`);
        }
        seenTexts.set(ct, el.id);
        if (!el.rect || !(el.rect.width > 0) || !(el.rect.height > 0)) {
          fail(`${def.pageKey}: element ${el.id} has a degenerate rect`);
        }
      }
      const goals = def.goals();
      goals.forEach(([goal, action, goldKey, goldText], i) => {
        let goldTargetId = null;
        if (goldKey) {
          goldTargetId = goldMap[goldKey] || null;
          if (!goldTargetId) fail(`${def.pageKey}: gold key ${goldKey} did not resolve to an extracted element`);
          if (!elements.some((el) => el.id === goldTargetId)) {
            fail(`${def.pageKey}: gold target ${goldTargetId} not in elements`);
          }
        }
        rows.push({
          example_id: `${def.slug}-${String(i + 1).padStart(3, '0')}`,
          goal,
          page_key: def.pageKey,
          goal_template: templateOf(goal),
          url: def.url,
          title: def.title,
          elements,
          gold_action: action,
          gold_target_id: goldTargetId,
          gold_text: action === 'type' ? goldText : null,
          source: 'harness',
        });
      });
      console.log(`${def.pageKey}: ${elements.length} elements, ${goals.length} goals`);
    }
  } finally {
    await browser.close();
  }

  rows.sort((a, b) => (a.example_id < b.example_id ? -1 : 1));
  const text = rows.map((r) => JSON.stringify(r)).join('\n') + '\n';
  fs.writeFileSync(outPath, text);
  const sha = crypto.createHash('sha256').update(text).digest('hex');
  console.log(`rows=${rows.length} templates=${templateCount} seed=${seed}`);
  console.log(`wrote ${outPath}`);
  console.log(`sha256=${sha}`);
}

const isMain = process.argv[1] && path.basename(process.argv[1]) === 'generate_dataset.mjs';
if (isMain) {
  main().catch((err) => {
    console.error('GENERATOR FAIL: ' + (err && err.stack ? err.stack : err));
    process.exit(1);
  });
}
