import { pgEnum, pgTable, text, timestamp } from 'drizzle-orm/pg-core';

export const paidPlan = pgEnum('paid_plan', ['pro', 'ultra']);

export const planGrants = pgTable('plan_grants', {
  tokenHash: text('token_hash').primaryKey(),
  plan: paidPlan('plan').notNull(),
  expiresAt: timestamp('expires_at', { withTimezone: true }).notNull(),
});
