CREATE TYPE "paid_plan" AS ENUM('pro', 'ultra');--> statement-breakpoint
CREATE TABLE "plan_grants" (
	"token_hash" text PRIMARY KEY,
	"plan" "paid_plan" NOT NULL,
	"expires_at" timestamp with time zone NOT NULL
);
